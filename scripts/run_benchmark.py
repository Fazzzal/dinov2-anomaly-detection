import argparse
import csv
import gc
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.mvtec import MVTecDataset
from src.metrics.anomaly_metrics import compute_metrics
from src.models.musc import DINOv2MuSc
from src.models.patchcore import DINOv2PatchCore

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]


def eval_fewshot(
    model: DINOv2PatchCore,
    data_root: str,
    category: str,
    k_shot: int,
    seed: int,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> dict:
    train_ds = MVTecDataset(data_root, category, split="train", img_size=img_size, k_shot=k_shot, seed=seed)
    test_ds = MVTecDataset(data_root, category, split="test", img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model.fit(train_loader)

    all_labels, all_scores, all_masks, all_maps = [], [], [], []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for batch in test_loader:
        scores, maps = model.predict(batch["image"])
        all_labels.append(batch["label"].numpy())
        all_scores.append(scores)
        all_masks.append(batch["mask"].numpy())
        all_maps.append(maps)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    metrics = compute_metrics(
        np.concatenate(all_labels),
        np.concatenate(all_scores),
        np.concatenate(all_masks),
        np.concatenate(all_maps),
    )
    metrics["ms_per_img"] = (elapsed / len(test_ds)) * 1000.0
    return metrics


def eval_zeroshot(
    model: DINOv2MuSc,
    data_root: str,
    category: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> dict:
    test_ds = MVTecDataset(data_root, category, split="test", img_size=img_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    pred_scores, pred_maps = model.predict(test_loader)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gt_labels = np.array([s["label"] for s in test_ds.samples], dtype=np.int64)
    gt_masks = np.stack([test_ds[i]["mask"].numpy() for i in range(len(test_ds))], axis=0)

    metrics = compute_metrics(gt_labels, pred_scores, gt_masks, pred_maps)
    metrics["ms_per_img"] = (elapsed / len(test_ds)) * 1000.0
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--shots", type=int, nargs="+", default=[0, 1, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--categories", type=str, nargs="+", default=MVTEC_CATEGORIES)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--out-csv", type=str, default="results/mvtec_ablation.csv")
    args = parser.parse_args()

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "backbone", "img_size", "category", "method", "k_shot", "seed",
        "image_auroc", "pixel_auroc", "aupro", "ms_per_img",
    ]
    rows = []

    fewshot_shots = [s for s in args.shots if s > 0]
    run_zeroshot = 0 in args.shots

    patchcore = DINOv2PatchCore(backbone=args.backbone, img_size=args.img_size) if fewshot_shots else None
    musc = DINOv2MuSc(backbone=args.backbone, img_size=args.img_size) if run_zeroshot else None

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for cat in args.categories:
            if run_zeroshot:
                m = eval_zeroshot(musc, args.data_root, cat, args.img_size, args.batch_size, args.num_workers)
                row = {
                    "backbone": args.backbone, "img_size": args.img_size, "category": cat,
                    "method": "MuSc", "k_shot": 0, "seed": -1,
                    "image_auroc": round(m["image_auroc"], 4),
                    "pixel_auroc": round(m["pixel_auroc"], 4),
                    "aupro": round(m["aupro"], 4),
                    "ms_per_img": round(m["ms_per_img"], 2),
                }
                writer.writerow(row)
                f.flush()
                rows.append(row)
                print(
                    f"[{cat:10s} | 0-shot MuSc     ] "
                    f"I-AUROC={row['image_auroc']:.4f} | P-AUROC={row['pixel_auroc']:.4f} | "
                    f"AUPRO={row['aupro']:.4f} | {row['ms_per_img']:.1f} ms/img"
                )

            for k in fewshot_shots:
                for seed in args.seeds:
                    m = eval_fewshot(
                        patchcore, args.data_root, cat, k, seed,
                        args.img_size, args.batch_size, args.num_workers,
                    )
                    row = {
                        "backbone": args.backbone, "img_size": args.img_size, "category": cat,
                        "method": "PatchCore", "k_shot": k, "seed": seed,
                        "image_auroc": round(m["image_auroc"], 4),
                        "pixel_auroc": round(m["pixel_auroc"], 4),
                        "aupro": round(m["aupro"], 4),
                        "ms_per_img": round(m["ms_per_img"], 2),
                    }
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
                    print(
                        f"[{cat:10s} | {k}-shot (s={seed:3d}) ] "
                        f"I-AUROC={row['image_auroc']:.4f} | P-AUROC={row['pixel_auroc']:.4f} | "
                        f"AUPRO={row['aupro']:.4f} | {row['ms_per_img']:.1f} ms/img"
                    )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n=== MVTec AD Mean Summary ===")
    print("| Shot | Method | Image AUROC | Pixel AUROC | Pixel AUPRO | Avg Latency (ms/img) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for k in sorted(set(args.shots)):
        subset = [r for r in rows if r["k_shot"] == k]
        method = subset[0]["method"]
        i_auc = np.mean([r["image_auroc"] for r in subset])
        p_auc = np.mean([r["pixel_auroc"] for r in subset])
        aupro = np.mean([r["aupro"] for r in subset])
        ms = np.mean([r["ms_per_img"] for r in subset])
        print(f"| {k}-shot | {method} | {i_auc:.4f} | {p_auc:.4f} | {aupro:.4f} | {ms:.1f} |")

    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
