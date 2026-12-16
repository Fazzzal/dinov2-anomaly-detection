import argparse
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.mvtec import MVTecDataset
from src.metrics.anomaly_metrics import compute_metrics
from src.models.patchcore import DINOv2PatchCore


def save_visualizations(
    out_dir: Path,
    paths: list[str],
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
    pred_scores: np.ndarray,
    img_size: int,
    top_n: int = 5,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    top_indices = np.argsort(pred_scores)[::-1][:top_n]

    vmin, vmax = float(pred_maps.min()), float(pred_maps.max())
    for rank, idx in enumerate(top_indices, start=1):
        img = Image.open(paths[idx]).convert("RGB").resize((img_size, img_size))
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(img)
        axes[0].set_title(f"Input (score={pred_scores[idx]:.3f})")

        axes[1].imshow(gt_masks[idx], cmap="gray")
        axes[1].set_title("Ground Truth Mask")

        axes[2].imshow(img)
        axes[2].imshow(pred_maps[idx], cmap="jet", alpha=0.45, vmin=vmin, vmax=vmax)
        axes[2].set_title("Predicted Heatmap")

        for ax in axes:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(out_dir / f"top_{rank}_{Path(paths[idx]).stem}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/mvtec_ad")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--k-shot", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    train_ds = MVTecDataset(
        root=args.data_root,
        category=args.category,
        split="train",
        img_size=args.img_size,
        k_shot=args.k_shot,
        seed=args.seed,
    )
    test_ds = MVTecDataset(
        root=args.data_root,
        category=args.category,
        split="test",
        img_size=args.img_size,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = DINOv2PatchCore(backbone=args.backbone, img_size=args.img_size)

    t0 = time.perf_counter()
    n_patches = model.fit(train_loader)
    fit_s = time.perf_counter() - t0
    print(f"[{args.category} | {args.k_shot}-shot] Memory bank: {n_patches} patches ({fit_s:.2f}s)")

    all_labels, all_scores, all_masks, all_maps, all_paths = [], [], [], [], []

    t_inf_start = time.perf_counter()
    for batch in tqdm(test_loader, desc=f"Evaluating {args.category}"):
        scores, maps = model.predict(batch["image"])
        all_labels.append(batch["label"].numpy())
        all_scores.append(scores)
        all_masks.append(batch["mask"].numpy())
        all_maps.append(maps)
        all_paths.extend(batch["path"])
    inf_total = time.perf_counter() - t_inf_start

    gt_labels = np.concatenate(all_labels)
    pred_scores = np.concatenate(all_scores)
    gt_masks = np.concatenate(all_masks)
    pred_maps = np.concatenate(all_maps)

    metrics = compute_metrics(gt_labels, pred_scores, gt_masks, pred_maps)
    ms_per_img = (inf_total / len(test_ds)) * 1000.0

    print(f"Image AUROC:  {metrics['image_auroc']:.4f}")
    print(f"Pixel AUROC:  {metrics['pixel_auroc']:.4f}")
    print(f"Pixel AUPRO:  {metrics['aupro']:.4f}")

    print(f"Avg Latency:  {ms_per_img:.1f} ms/image ({model.device})")

    vis_dir = Path("results") / f"{args.category}_{args.k_shot}shot"
    save_visualizations(vis_dir, all_paths, gt_masks, pred_maps, pred_scores, args.img_size)
    print(f"Saved heatmaps to {vis_dir}")


if __name__ == "__main__":
    main()
