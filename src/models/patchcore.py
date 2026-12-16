import faiss
import numpy as np
from scipy.ndimage import gaussian_filter
import timm
import torch
import torch.nn.functional as F


class DINOv2PatchCore:
    """Few-shot PatchCore using frozen multi-layer DINOv2 patch tokens and FAISS."""

    def __init__(
        self,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        layers: tuple[int, ...] = (5, 8, 11),
        img_size: int = 448,
        k_neighbors: int = 3,
        sigma: float = 4.0,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layers = list(layers)
        self.img_size = img_size
        self.k_neighbors = k_neighbors
        self.sigma = sigma

        self.model = timm.create_model(
            backbone,
            pretrained=True,
            dynamic_img_size=True,
        ).to(self.device).eval()

        patch_size = self.model.patch_embed.patch_size[0]
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.grid_size = img_size // patch_size

        self.index: faiss.Index | None = None

    @torch.inference_mode()
    def extract_patch_embeddings(self, images: torch.Tensor) -> np.ndarray:
        """
        Args:
            images: Tensor of shape (B, 3, H, W)
        Returns:
            L2-normalized patch embeddings of shape (B, N_patches, D_total) as float32 numpy array
        """
        images = images.to(self.device)
        intermediates = self.model.forward_intermediates(
            images,
            indices=self.layers,
            return_prefix_tokens=False,
            norm=True,
            stop_early=True,
            output_fmt="NLC",
            intermediates_only=True,
        )

        # Normalize each layer independently before concatenating
        normed_layers = [F.normalize(feat, p=2, dim=-1) for feat in intermediates]
        combined = torch.cat(normed_layers, dim=-1)
        combined = F.normalize(combined, p=2, dim=-1)
        return combined.cpu().numpy().astype(np.float32)

    def fit(self, dataloader, coreset_ratio: float = 1.0, seed: int = 42) -> int:
        """Builds the FAISS inner-product memory bank from normal reference images."""
        all_patches = []
        for batch in dataloader:
            patches = self.extract_patch_embeddings(batch["image"])  # (B, N, D)
            all_patches.append(patches.reshape(-1, patches.shape[-1]))

        memory_bank = np.concatenate(all_patches, axis=0)

        if 0.0 < coreset_ratio < 1.0:
            rng = np.random.default_rng(seed)
            n_keep = max(1, int(len(memory_bank) * coreset_ratio))
            keep_idx = rng.choice(len(memory_bank), size=n_keep, replace=False)
            memory_bank = memory_bank[keep_idx]

        memory_bank = np.ascontiguousarray(memory_bank, dtype=np.float32)
        dim = memory_bank.shape[1]

        # Inner product on L2-normalized vectors equals cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(memory_bank)
        return self.index.ntotal

    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            images: Tensor of shape (B, 3, H, W)
        Returns:
            image_scores: (B,) anomaly scores
            anomaly_maps: (B, img_size, img_size) pixel-level heatmaps
        """
        if self.index is None:
            raise RuntimeError("Call fit() before predict().")

        patches = self.extract_patch_embeddings(images)  # (B, N, D)
        batch_size, num_patches, dim = patches.shape
        flat_patches = np.ascontiguousarray(patches.reshape(-1, dim), dtype=np.float32)

        k = min(self.k_neighbors, self.index.ntotal)
        similarities, _ = self.index.search(flat_patches, k)

        # Cosine distance averaged across k nearest normal patches
        distances = 1.0 - similarities.mean(axis=1)
        patch_maps = distances.reshape(batch_size, self.grid_size, self.grid_size)

        # Upsample patch grid to full image resolution and smooth
        patch_tensor = torch.from_numpy(patch_maps).unsqueeze(1)  # (B, 1, G, G)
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
