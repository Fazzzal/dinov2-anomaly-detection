from pathlib import Path
import faiss
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process
from scipy.ndimage import gaussian_filter
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2FeatureExtractor(nn.Module):
    """Wraps timm DINOv2 multi-layer patch extraction and L2 normalization for ONNX export."""

    def __init__(
        self,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        layers: tuple[int, ...] = (5, 8, 11),
        img_size: int = 224,
    ):
        super().__init__()
        self.layers = list(layers)
        # dynamic_img_size=False bakes resized pos_embed as a static parameter,
        # avoiding unsupported aten::_upsample_bicubic2d_aa ops during ONNX export.
        self.model = timm.create_model(
            backbone,
            pretrained=True,
            img_size=img_size,
            dynamic_img_size=False,
        ).eval()

        patch_size = self.model.patch_embed.patch_size[0]
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.grid_size = img_size // patch_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        intermediates = self.model.forward_intermediates(
            images,
            indices=self.layers,
            return_prefix_tokens=False,
            norm=True,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )
        normed = [F.normalize(feat, p=2, dim=-1) for feat in intermediates]
        combined = torch.cat(normed, dim=-1)
        return F.normalize(combined, p=2, dim=-1)


def export_dinov2_onnx(
    backbone: str,
    layers: tuple[int, ...],
    img_size: int,
    out_dir: str | Path = "results/onnx_models",
    force: bool = False,
) -> tuple[Path, Path]:
    """Exports FP32 and dynamically quantized INT8 ONNX models."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{backbone.split('.')[0]}_{img_size}"
    fp32_path = out_dir / f"{tag}_fp32.onnx"
    prep_path = out_dir / f"{tag}_prep.onnx"
    int8_path = out_dir / f"{tag}_int8.onnx"

    if force or not fp32_path.exists():
        wrapper = DINOv2FeatureExtractor(backbone=backbone, layers=layers, img_size=img_size)
        dummy = torch.randn(1, 3, img_size, img_size)

        torch.onnx.export(
            wrapper,
            (dummy,),
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["patch_embeddings"],
            dynamic_axes={
                "images": {0: "batch_size"},
                "patch_embeddings": {0: "batch_size"},
            },
            dynamo=False,
        )

    if force or not int8_path.exists():
        quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        if prep_path.exists():
            prep_path.unlink()

    return fp32_path, int8_path


class ONNXDINOv2PatchCore:
    """CPU-optimized PatchCore using ONNX Runtime for feature extraction and FAISS for k-NN."""

    def __init__(
        self,
        onnx_path: str | Path,
        img_size: int = 224,
        patch_size: int = 14,
        k_neighbors: int = 3,
        sigma: float = 4.0,
        intra_op_threads: int = 0,
    ):
        self.img_size = img_size
        self.grid_size = img_size // patch_size
        self.k_neighbors = k_neighbors
        self.sigma = sigma

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_threads

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.index: faiss.Index | None = None

    def extract_patch_embeddings(self, images: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(images, torch.Tensor):
            arr = images.detach().cpu().numpy().astype(np.float32)
        else:
            arr = np.asarray(images, dtype=np.float32)

        outputs = self.session.run([self.output_name], {self.input_name: arr})[0]
        return np.ascontiguousarray(outputs, dtype=np.float32)

    def fit(self, dataloader) -> int:
        all_patches = []
        for batch in dataloader:
            patches = self.extract_patch_embeddings(batch["image"])
            all_patches.append(patches.reshape(-1, patches.shape[-1]))

        memory_bank = np.ascontiguousarray(np.concatenate(all_patches, axis=0), dtype=np.float32)
        self.index = faiss.IndexFlatIP(memory_bank.shape[1])
        self.index.add(memory_bank)
        return self.index.ntotal

    def predict(self, images: torch.Tensor | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None:
            raise RuntimeError("Call fit() before predict().")

        patches = self.extract_patch_embeddings(images)
        batch_size, _, dim = patches.shape
        flat_patches = np.ascontiguousarray(patches.reshape(-1, dim), dtype=np.float32)

        k = min(self.k_neighbors, self.index.ntotal)
        similarities, _ = self.index.search(flat_patches, k)

        distances = 1.0 - similarities.mean(axis=1)
        patch_maps = distances.reshape(batch_size, self.grid_size, self.grid_size)

        patch_tensor = torch.from_numpy(patch_maps).unsqueeze(1)
        upsampled = F.interpolate(
            patch_tensor,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).numpy()

        anomaly_maps = np.stack(
            [gaussian_filter(m, sigma=self.sigma) for m in upsampled],
            axis=0,
        )
        image_scores = anomaly_maps.reshape(batch_size, -1).max(axis=1)
        return image_scores, anomaly_maps
