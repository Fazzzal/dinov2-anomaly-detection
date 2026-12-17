from pathlib import Path
import time
import faiss
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter, zoom
import streamlit as st

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
MODEL_DIR = Path(__file__).parent / "models"

PATCH_SIZE = 14


def discover_models() -> dict[str, Path]:
    if not MODEL_DIR.exists():
        return {}
    return {p.name: p for p in sorted(MODEL_DIR.glob("*.onnx"))}


@st.cache_resource(show_spinner="Loading ONNX Runtime session...")
def load_session(model_path: str) -> tuple[ort.InferenceSession, str, str, int]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        model_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    # Infer baked static resolution (e.g. 224 or 448) from ONNX input shape
    img_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 224
    return session, inp.name, out.name, img_size


def preprocess_image(pil_img: Image.Image, img_size: int) -> tuple[np.ndarray, Image.Image]:
    resized = pil_img.convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(tensor, dtype=np.float32), resized


def extract_patches(
    session: ort.InferenceSession, input_name: str, output_name: str, batch: np.ndarray
) -> np.ndarray:
    out = session.run([output_name], {input_name: batch})[0]
    return np.ascontiguousarray(out, dtype=np.float32)


def upsample_and_smooth(patch_map: np.ndarray, img_size: int, sigma: float = 4.0) -> np.ndarray:
    scale = img_size / patch_map.shape[0]
    upsampled = zoom(patch_map, zoom=scale, order=1)
    return gaussian_filter(upsampled, sigma=sigma)


def run_fewshot(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    ref_images: list[Image.Image],
    test_image: Image.Image,
    img_size: int,
    k_neighbors: int,
    sigma: float,
) -> tuple[float, np.ndarray, Image.Image, float, float]:
    grid_size = img_size // PATCH_SIZE

    t_fit = time.perf_counter()
    ref_patches = []
    for img in ref_images:
        tensor, _ = preprocess_image(img, img_size)
        patches = extract_patches(session, input_name, output_name, tensor)
        ref_patches.append(patches.reshape(-1, patches.shape[-1]))
    memory_bank = np.ascontiguousarray(np.concatenate(ref_patches, axis=0), dtype=np.float32)
    index = faiss.IndexFlatIP(memory_bank.shape[1])
    index.add(memory_bank)
    fit_ms = (time.perf_counter() - t_fit) * 1000.0

    t_inf = time.perf_counter()
    test_tensor, resized_test = preprocess_image(test_image, img_size)
    test_patches = extract_patches(session, input_name, output_name, test_tensor)[0]
    k = min(k_neighbors, index.ntotal)
    sims, _ = index.search(test_patches, k)
    dists = (1.0 - sims.mean(axis=1)).reshape(grid_size, grid_size)
    anomaly_map = upsample_and_smooth(dists, img_size=img_size, sigma=sigma)
    score = float(anomaly_map.max())
    inf_ms = (time.perf_counter() - t_inf) * 1000.0

    return score, anomaly_map, resized_test, fit_ms, inf_ms


def run_zeroshot_musc(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    images: list[Image.Image],
    img_size: int,
    r_list: tuple[int, ...] = (1, 3, 5),
    interval_ratio: float = 0.3,
    sigma: float = 4.0,
) -> tuple[np.ndarray, list[np.ndarray], list[Image.Image], float]:
    grid_size = img_size // PATCH_SIZE
    t0 = time.perf_counter()

    feats_list, resized_list = [], []
    for img in images:
        tensor, resized = preprocess_image(img, img_size)
        feats_list.append(extract_patches(session, input_name, output_name, tensor)[0])
        resized_list.append(resized)

    base_feats = np.stack(feats_list, axis=0)  # (M, N, D)
    m, n, d = base_feats.shape
    k = max(1, int(round((m - 1) * interval_ratio)))

    scale_maps = []
    for r in r_list:
        if r == 1:
            agg = base_feats
        else:
            grids = base_feats.reshape(m, grid_size, grid_size, d)
            pooled = np.stack(
                [uniform_filter(g, size=(r, r, 1), mode="constant", cval=0.0) for g in grids],
                axis=0,
            ).reshape(m, n, d)
            norms = np.linalg.norm(pooled, axis=-1, keepdims=True) + 1e-8
            agg = (pooled / norms).astype(np.float32)

        dist_mat = np.full((m, m, n), np.inf, dtype=np.float32)
        for i in range(m):
            for j in range(i + 1, m):
                sim = agg[i] @ agg[j].T
                dist_mat[i, j] = 1.0 - sim.max(axis=1)
                dist_mat[j, i] = 1.0 - sim.max(axis=0)

        sorted_dists = np.sort(dist_mat, axis=1)
        patch_scores = sorted_dists[:, :k, :].mean(axis=1)
        scale_maps.append(patch_scores.reshape(m, grid_size, grid_size))

    mean_maps = np.mean(scale_maps, axis=0)
    anomaly_maps = [upsample_and_smooth(pm, img_size=img_size, sigma=sigma) for pm in mean_maps]
    scores = np.array([float(am.max()) for am in anomaly_maps], dtype=np.float32)
    total_ms = (time.perf_counter() - t0) * 1000.0

    return scores, anomaly_maps, resized_list, total_ms


def render_overlay(image: Image.Image, amap: np.ndarray, vmin: float, vmax: float, alpha: float = 0.45) -> np.ndarray:
    norm = np.clip((amap - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cmap = plt.get_cmap("jet")(norm)[..., :3]
    base = np.asarray(image, dtype=np.float32) / 255.0
    blended = (1.0 - alpha) * base + alpha * cmap
    return np.clip(blended * 255.0, 0, 255).astype(np.uint8)


# --- Streamlit UI ---
st.set_page_config(page_title="DINOv2 Industrial Anomaly Detection", layout="wide")
st.title("DINOv2 Industrial Anomaly Detection (ONNX Runtime)")
st.caption("Few-Shot PatchCore (FAISS) & Zero-Shot Mutual Scoring (MuSc) running on CPU via ONNX Runtime.")

models = discover_models()
if not models:
    st.error("No `.onnx` model files found in `models/`. Copy your exported FP32/INT8 ONNX models into `models/` and restart.")
    st.stop()

with st.sidebar:
    st.header("Configuration")
    selected_model = st.selectbox("ONNX Model", list(models.keys()))
    model_path = models[selected_model]
    st.caption(f"Disk size: {model_path.stat().st_size / (1024 ** 2):.1f} MB")

    mode = st.radio("Detection Mode", ["Few-Shot PatchCore (FAISS)", "Zero-Shot Mutual Scoring (MuSc)"])
    sigma = st.slider("Gaussian Smoothing (σ)", 1.0, 8.0, 4.0, 0.5)
    alpha = st.slider("Heatmap Opacity", 0.1, 0.9, 0.45, 0.05)
    if mode.startswith("Few-Shot"):
        k_neighbors = st.slider("FAISS k-Nearest Neighbors", 1, 9, 3, 1)

session, input_name, output_name, img_size = load_session(str(model_path))

if mode.startswith("Few-Shot"):
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        ref_files = st.file_uploader(
            "1. Upload 1–8 Normal Reference Images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
    with col_up2:
        test_file = st.file_uploader(
            "2. Upload 1 Test Image to Inspect",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=False,
        )

    if ref_files and test_file:
        ref_imgs = [Image.open(f) for f in ref_files]
        test_img = Image.open(test_file)

        score, amap, resized_test, fit_ms, inf_ms = run_fewshot(
            session, input_name, output_name, ref_imgs, test_img, img_size, k_neighbors, sigma
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Anomaly Score", f"{score:.4f}")
        m2.metric("Inference Latency", f"{inf_ms:.1f} ms")
        m3.metric("Throughput", f"{1000.0 / inf_ms:.1f} FPS")
        m4.metric("Memory Bank Fit", f"{fit_ms:.0f} ms ({len(ref_imgs)}-shot)")

        thresh = st.slider(
            "Defect Mask Threshold",
            float(amap.min()),
            float(amap.max()),
            float(np.percentile(amap, 95)),
            step=0.005,
        )

        overlay = render_overlay(resized_test, amap, float(amap.min()), float(amap.max()), alpha=alpha)
        binary_mask = ((amap >= thresh).astype(np.uint8)) * 255

        c1, c2, c3 = st.columns(3)
        c1.image(resized_test, caption=f"Test Input ({img_size}x{img_size})", use_container_width=True)
        c2.image(overlay, caption="Anomaly Heatmap Overlay", use_container_width=True)
        c3.image(binary_mask, caption=f"Predicted Defect Mask (>= {thresh:.3f})", use_container_width=True)
    else:
        st.info("Upload at least 1 normal reference image and 1 test image to run inspection.")

else:
    batch_files = st.file_uploader(
        "Upload an Unlabeled Batch (4+ images, mostly normal with optional defects)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
    if batch_files and len(batch_files) >= 3:
        imgs = [Image.open(f) for f in batch_files]
        names = [f.name for f in batch_files]

        scores, amaps, resized_imgs, total_ms = run_zeroshot_musc(
            session, input_name, output_name, imgs, img_size, sigma=sigma
        )

        m1, m2 = st.columns(2)
        m1.metric("Batch Size", f"{len(imgs)} unlabeled images")
        m2.metric("Avg Latency", f"{total_ms / len(imgs):.1f} ms/image")

        vmin = min(float(a.min()) for a in amaps)
        vmax = max(float(a.max()) for a in amaps)

        st.subheader("Ranked by Anomaly Score (Highest First)")
        order = np.argsort(scores)[::-1]
        cols = st.columns(min(4, len(order)))
        for idx, img_idx in enumerate(order):
            overlay = render_overlay(resized_imgs[img_idx], amaps[img_idx], vmin, vmax, alpha=alpha)
            with cols[idx % len(cols)]:
                st.image(
                    overlay,
                    caption=f"#{idx + 1} {names[img_idx]} | score={scores[img_idx]:.3f}",
                    use_container_width=True,
                )
    else:
        st.info("Upload at least 3 unlabeled images of the same object category to run Zero-Shot MuSc.")