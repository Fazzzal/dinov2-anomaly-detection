import argparse
from pathlib import Path
import time
import numpy as np
from torch.utils.data import DataLoader

from scripts.run_fewshot import save_visualizations
from src.datasets.mvtec import MVTecDataset
from src.metrics.anomaly_metrics import compute_metrics
from src.models.musc import DINOv2MuSc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/mvtec_ad")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=224, help="Use 224 on CPU, 448 on GPU")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--r-list", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--interval-ratio", type=float, default=0.3)
    parser.add_argument("--no-rscin", action="store_true")
    args = parser.parse_args()

    # Zero-shot: only the unlabeled test split is loaded
    test_ds = MVTecDataset(
        root=args.data_root,
        category=args.category,
        split="test",
        img_size=args.img_size,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = DINOv2MuSc(
        backbone=args.backbone,
        img_size=args.img_size,
        r_list=tuple(args.r_list),
        interval_ratio=args.interval_ratio,
        use_rscin=not args.no_rscin,
    )

    t0 = time.perf_counter()
    pred_scores, pred_maps = model.predict(test_loader)
    elapsed = time.perf_counter() - t0

    gt_labels = np.array([s["label"] for s in test_ds.samples], dtype=np.int64)
    gt_masks = np.stack([test_ds[i]["mask"].numpy() for i in range(len(test_ds))], axis=0)
    paths = [str(s["image_path"]) for s in test_ds.samples]

    metrics = compute_metrics(gt_labels, pred_scores, gt_masks, pred_maps)
    ms_per_img = (elapsed / len(test_ds)) * 1000.0

    print(f"[{args.category} | 0-shot MuSc | r={args.r_list} | {args.img_size}px]")
    print(f"Image AUROC:  {metrics['image_auroc']:.4f}")
    print(f"Pixel AUROC:  {metrics['pixel_auroc']:.4f}")
    print(f"Pixel AUPRO:  {metrics['aupro']:.4f}")
    print(f"Avg Latency:  {ms_per_img:.1f} ms/image ({model.device})")

    vis_dir = Path("results") / f"{args.category}_0shot_musc"
    save_visualizations(vis_dir, paths, gt_masks, pred_maps, pred_scores, args.img_size)
    print(f"Saved heatmaps to {vis_dir}")


if __name__ == "__main__":
    main()
