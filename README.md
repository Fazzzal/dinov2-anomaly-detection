# Few-Shot & Zero-Shot Industrial Anomaly Detection with DINOv2

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8%20CPU-005ced.svg)](https://onnxruntime.ai/)
[![FAISS](https://img.shields.io/badge/FAISS-kNN%20Index-00a3e0.svg)](https://github.com/facebookresearch/faiss)

Training-free industrial defect detection and pixel-level localization using frozen multi-layer **DINOv2** Vision Transformer features. The repository implements both **Few-Shot PatchCore (FAISS)** and **Zero-Shot Mutual Scoring (MuSc)**, evaluated across all 15 **MVTec AD** categories, alongside an **ONNX Runtime INT8** edge-inference pipeline and a local **Streamlit** inspection UI.

![Sample Anomaly Heatmaps](assets/sample_heatmaps.png)
*(Add a 3-panel input / ground-truth / heatmap image from `results/bottle_4shot/` here)*

---

## Key Highlights

* **Zero-Shot Beats 1-Shot:** On MVTec AD (15 categories, 448×448), **0-shot DINOv2 MuSc (ViT-B/14)** achieves **0.9600 Image AUROC** and **0.9501 Pixel AUPRO** without using any normal training images—outperforming 1-shot PatchCore (`0.9315` Image AUROC, `0.9193` AUPRO) and reaching `1.0000` Image AUROC on 5 categories (`bottle`, `grid`, `leather`, `tile`, `toothbrush`).
* **Strong Few-Shot Scaling:** **8-shot DINOv2 PatchCore (ViT-B/14)** reaches **0.9710 Image AUROC**, **0.9769 Pixel AUROC**, and **0.9485 Pixel AUPRO** across all 15 categories.
* **Lightweight CPU Deployment:** Exporting the multi-layer ViT-S/14 feature extractor to **ONNX Runtime INT8** reduces model disk size by **72.5%** (`84.1 MB → 23.1 MB`) and speeds up single-frame CPU inference by **1.19×** (`484.9 ms → 407.1 ms`) with only `-0.0024` Image AUROC delta and `+0.0003` AUPRO gain.

---

## Architecture & Methods

Because DINOv2 remains completely frozen, the system requires **zero gradient-based training** and adapts to new object categories in milliseconds.

1. **Multi-Layer Patch Feature Extraction:** Extracts dense spatial patch tokens from intermediate and final ViT blocks (`layers = 5, 8, 11`), L2-normalizes each layer independently, and concatenates them to capture both fine surface textures and global object structure.
2. **Few-Shot Branch — DINOv2 PatchCore (`src/models/patchcore.py`):** Indexes patch embeddings from $k \in \{1, 4, 8\}$ normal reference images in a **FAISS** inner-product memory bank (`IndexFlatIP`) and scores test patches by mean cosine distance to their $k$-nearest normal patches.
3. **Zero-Shot Branch — DINOv2 MuSc (`src/models/musc.py`):** Uses **0 normal training images**. Applies Local Neighborhood Aggregation with Multiple Degrees (**LNAMD**, $r \in \{1, 3, 5\}$), symmetric pairwise **Mutual Scoring (MSM)** across an unlabeled batch with interval averaging (lowest 30% distances), and **RsCIN** image-level neighborhood re-scoring.
4. **Edge Inference & Local UI (`src/models/onnx_patchcore.py`, `app.py`):** Bakes static positional embeddings into the ONNX graph (`opset 17`), applies dynamic **INT8 (`QUInt8`)** quantization to `MatMul`/`Gemm` ops, and serves both detection modes in a local **Streamlit** app (with a PyTorch-free `Dockerfile`).

---

## Benchmark Results

### 1. MVTec AD 15-Category Ablation (448×448, Kaggle T4 GPU)
Mean scores across all 15 MVTec AD categories (`seed = 42` for few-shot sampling), reporting Image AUROC, Pixel AUROC, Pixel **AUPRO** ($\text{FPR} \le 0.3$), and mean inference latency.

| Backbone | Shot | Method | Image AUROC | Pixel AUROC | Pixel AUPRO | Latency (ms/img) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **DINOv2 ViT-S/14** | 0-shot | MuSc | 0.9520 | **0.9785** | 0.9461 | 231.3 |
| **DINOv2 ViT-S/14** | 1-shot | PatchCore (FAISS) | 0.9106 | 0.9651 | 0.9112 | **65.0** |
| **DINOv2 ViT-S/14** | 4-shot | PatchCore (FAISS) | 0.9456 | 0.9752 | 0.9361 | 102.6 |
| **DINOv2 ViT-S/14** | 8-shot | PatchCore (FAISS) | 0.9574 | 0.9772 | 0.9419 | 150.2 |
| **DINOv2 ViT-B/14** | 0-shot | MuSc | 0.9600 | 0.9780 | **0.9501** | 385.2 |
| **DINOv2 ViT-B/14** | 1-shot | PatchCore (FAISS) | 0.9315 | 0.9650 | 0.9193 | 123.3 |
| **DINOv2 ViT-B/14** | 4-shot | PatchCore (FAISS) | 0.9612 | 0.9751 | 0.9430 | 191.2 |
| **DINOv2 ViT-B/14** | 8-shot | PatchCore (FAISS) | **0.9710** | 0.9769 | 0.9485 | 280.5 |

* **Backbone Tradeoff:** `ViT-S/14` runs **1.7×–1.9× faster** than `ViT-B/14` while staying within `0.0136` Image AUROC and `0.0066` AUPRO at 8-shot, making it the stronger default for edge hardware.

### 2. CPU Edge Inference & Quantization Benchmark (`bottle`, 4-shot, ViT-S/14 @ 224×224, BS=1)
Benchmarked at `batch_size = 1` to simulate single-frame conveyor-belt inspection on CPU.

| Runtime | Disk Size (MB) | Mean (ms) | P95 (ms) | FPS | Speedup | Image AUROC (Δ) | Pixel AUROC | AUPRO (Δ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (CPU)** | 84.1 | 484.91 | 513.30 | 2.06 | 1.00× | 1.0000 (+0.0000) | 0.9894 | 0.9727 (+0.0000) |
| **ONNX Runtime FP32 (CPU)** | 83.7 | 510.25 | 638.59 | 1.96 | 0.95× | 1.0000 (+0.0000) | 0.9894 | 0.9727 (+0.0000) |
| **ONNX Runtime INT8 (CPU)** | **23.1** | **407.05** | 533.91 | **2.46** | **1.19×** | 0.9976 (-0.0024) | 0.9893 | **0.9730 (+0.0003)** |

* **Exact Export Parity:** ONNX Runtime FP32 matches PyTorch FP32 to 4 decimal places across Image AUROC, Pixel AUROC, and AUPRO.
* **Compression:** Dynamic INT8 quantization shrinks the model by **72.5% (3.64× smaller)** while preserving pixel-level localization (`+0.0003` AUPRO).

---

## Failure Modes & Error Analysis

* **Arbitrary 360° Rotation (`screw`):** `screw` is the primary bottleneck across all regimes—`0.5725` Image AUROC in 0-shot MuSc and `0.4872` in 1-shot PatchCore (ViT-B/14)—because arbitrary in-plane orientations create benign patch mismatches against a small reference set. Scaling from 1-shot to 8-shot produces the largest single-category gain (`+0.2791` → `0.7663`), and adding rotation-augmented reference views would close the remaining gap.
* **High Layout Variance (`transistor`, `cable`):** Categories with multi-component layouts benefit strongly from additional normal references (`transistor`: `0.8421 → 0.9746`, `cable`: `0.8594 → 0.9640` from 1-shot to 8-shot on ViT-B/14).
* **Structural vs. Logical Anomalies:** Dense patch matching excels on local surface defects (scratches, dents, stains) but is inherently weaker on *logical* anomalies (e.g., misplaced components or wrong cable routing) where every individual patch appears locally normal.
* **Zero-Shot Batch Assumption:** MuSc assumes that most images in an unlabeled test batch are normal; high defect ratios (> 40%) in a small batch degrade mutual-scoring precision.

---

## Repository Structure

```text
dinov2-anomaly-detection/
├── src/
│   ├── datasets/mvtec.py          # MVTec AD k-shot & pixel-mask loader
│   ├── metrics/anomaly_metrics.py # Vectorized AUPRO, Pixel/Image AUROC
│   └── models/
│       ├── patchcore.py           # Few-shot DINOv2 PatchCore + FAISS
│       ├── musc.py                # Zero-shot DINOv2 MuSc (LNAMD + MSM + RsCIN)
│       └── onnx_patchcore.py      # ONNX export, INT8 quantization & ORT engine
├── scripts/
│   ├── run_fewshot.py             # Single-category few-shot evaluation + heatmaps
│   ├── run_zeroshot.py            # Single-category zero-shot MuSc evaluation
│   ├── run_benchmark.py           # Full 15-category MVTec AD ablation sweep
│   └── benchmark_onnx.py          # PyTorch vs. ONNX FP32 vs. INT8 CPU profiler
├── app.py                         # Local Streamlit UI (ONNX Runtime + FAISS only)
├── Dockerfile                     # PyTorch-free containerized demo spec
├── requirements.txt               # Full development & evaluation dependencies
└── requirements-demo.txt          # Lightweight ONNX Runtime demo dependencies
```

---

## Quickstart

### 1. Install Dependencies
```bash
git clone [https://github.com/Fazzzal/dinov2-anomaly-detection.git](https://github.com/Fazzzal/dinov2-anomaly-detection.git)
cd dinov2-anomaly-detection
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Few-Shot & Zero-Shot Evaluation
Place MVTec AD categories under `data/mvtec_ad/<category>/`, then run:

```bash
# 4-shot DINOv2 PatchCore (FAISS)
python -m scripts.run_fewshot --category bottle --k-shot 4 --img-size 448

# 0-shot DINOv2 MuSc (no training images used)
python -m scripts.run_zeroshot --category bottle --img-size 224

# Full 15-category ablation sweep
python -m scripts.run_benchmark --data-root data/mvtec_ad --shots 0 1 4 8 --img-size 448
```

### 3. Export to ONNX & Run CPU Benchmark
```bash
python -m scripts.benchmark_onnx --category bottle --k-shot 4 --img-size 224
```

### 4. Run the Interactive Streamlit Demo Locally (or via Docker)
Copy the exported `.onnx` model(s) from `results/onnx_models/` into `models/`, then launch:

```bash
streamlit run app.py
```

Or build and run the PyTorch-free Docker container locally:

```bash
docker build -t dinov2-anomaly-demo .
docker run -p 7860:7860 dinov2-anomaly-demo
```

---

## References
* Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (TMLR 2024)
* Roth et al., *Towards Total Recall in Industrial Anomaly Detection (PatchCore)* (CVPR 2022)
* Li et al., *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images* (ICLR 2024)
* Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection* (CVPR 2019)
