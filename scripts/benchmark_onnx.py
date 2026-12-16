import argparse
import csv
import gc
import os
from pathlib import Path
import time
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

from src.datasets.mvtec import MVTecDataset
from src.metrics.anomaly_metrics import compute_metrics
from src.models.onnx_patchcore import ONNXDINOv2PatchCore, export_dinov2_onnx
from src.models.patchcore import DINOv2PatchCore


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def benchmark_engine(
    name: str,
    model,
    train_loader: DataLoader,
    test_loader: DataLoader,
    disk_mb: float,
    warmup_runs: int = 5,
) -> dict:
    rss_before = get_rss_mb()
    model.fit(train_loader)

    # Warmup passes so JIT/thread-pool setup is excluded from latency
    first_batch = next(iter(test_loader))["image"]
    for _ in range(warmup_runs):
        model.predict(first_batch)

    latencies_ms = []
    all_labels, all_scores, all_masks, all_maps = [], [], [], []
    peak_rss = get_rss_mb()

    for batch in test_loader:
        t0 = time.perf_counter()
        scores, maps = model.predict(batch["image"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        bs = len(scores)
        latencies_ms.extend([elapsed_ms / bs] * bs)
        all_labels.append(batch["label"].numpy())
        all_scores.append(scores)
        all_masks.append(batch["mask"].numpy())
        all_maps.append(maps)
        peak_rss = max(peak_rss, get_rss_mb())

    metrics = compute_metrics(
        np.concatenate(all_labels),
        np.concatenate(all_scores),
        np.concatenate(all_masks),
        np.concatenate(all_maps),
    )

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / mean_ms

    return {
        "runtime": name,
        "disk_mb": round(disk_mb, 1),
        "rss_delta_mb": round(max(0.0, peak_rss - rss_before), 1),
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(fps, 2),
        "image_auroc": round(metrics["image_auroc"], 4),
        "pixel_auroc": round(metrics["pixel_auroc"], 4),
        "aupro": round(metrics["aupro"], 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/mvtec_ad")
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--k-shot", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--layers", type=int, nargs="+", default=[5, 8, 11])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--threads", type=int, default=0, help="0 = runtime default")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--out-csv", type=str, default="results/onnx_cpu_benchmark.csv")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    print(f"Exporting / loading ONNX models ({args.backbone} @ {args.img_size}px)...")
    fp32_path, int8_path = export_dinov2_onnx(
        backbone=args.backbone,
        layers=tuple(args.layers),
        img_size=args.img_size,
        force=args.force_export,
    )
    fp32_mb = fp32_path.stat().st_size / (1024 ** 2)
    int8_mb = int8_path.stat().st_size / (1024 ** 2)

    train_ds = MVTecDataset(
        args.data_root, args.category, split="train",
        img_size=args.img_size, k_shot=args.k_shot, seed=args.seed,
    )
    test_ds = MVTecDataset(args.data_root, args.category, split="test", img_size=args.img_size)

    # batch_size=1 reflects real-time single-camera conveyor inspection latency
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    results = []

    # 1. PyTorch FP32 (CPU)
    pt_model = DINOv2PatchCore(
        backbone=args.backbone,
        layers=tuple(args.layers),
        img_size=args.img_size,
        device="cpu",
    )
    pt_param_mb = sum(p.numel() * p.element_size() for p in pt_model.model.parameters()) / (1024 ** 2)
    results.append(benchmark_engine("PyTorch FP32 (CPU)", pt_model, train_loader, test_loader, pt_param_mb))
    del pt_model
    gc.collect()

    # 2. ONNX Runtime FP32 (CPU)
    ort_fp32 = ONNXDINOv2PatchCore(
        fp32_path, img_size=args.img_size, intra_op_threads=args.threads,
    )
    results.append(benchmark_engine("ONNX Runtime FP32 (CPU)", ort_fp32, train_loader, test_loader, fp32_mb))
    del ort_fp32
    gc.collect()

    # 3. ONNX Runtime INT8 (CPU)
    ort_int8 = ONNXDINOv2PatchCore(
        int8_path, img_size=args.img_size, intra_op_threads=args.threads,
    )
    results.append(benchmark_engine("ONNX Runtime INT8 (CPU)", ort_int8, train_loader, test_loader, int8_mb))
    del ort_int8
    gc.collect()

    # Add speedup and AUROC delta relative to PyTorch FP32 baseline
    base = results[0]
    for r in results:
        r["speedup"] = round(base["mean_ms"] / r["mean_ms"], 2)
        r["delta_i_auroc"] = round(r["image_auroc"] - base["image_auroc"], 4)
        r["delta_aupro"] = round(r["aupro"] - base["aupro"], 4)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n=== CPU Edge Benchmark ({args.category} | {args.k_shot}-shot | {args.img_size}px | BS=1) ===")
    print("| Runtime | Size (MB) | Mean (ms) | P95 (ms) | FPS | Speedup | I-AUROC (Δ) | P-AUROC | AUPRO (Δ) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['runtime']} | {r['disk_mb']:.1f} | {r['mean_ms']:.1f} | {r['p95_ms']:.1f} | "
            f"{r['fps']:.2f} | {r['speedup']:.2f}x | {r['image_auroc']:.4f} ({r['delta_i_auroc']:+.4f}) | "
            f"{r['pixel_auroc']:.4f} | {r['aupro']:.4f} ({r['delta_aupro']:+.4f}) |"
        )
    print(f"\nSaved benchmark CSV to {out_path}")


if __name__ == "__main__":
    main()
