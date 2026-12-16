import numpy as np
from scipy.ndimage import gaussian_filter
import timm
import torch
import torch.nn.functional as F


class DINOv2MuSc:
    """Zero-shot industrial anomaly detection via Mutual Scoring (MuSc) with DINOv2."""

    def __init__(
        self,
        backbone: str = "vit_small_patch14_dinov2.lvd142m",
        layers: tuple[int, ...] = (5, 8, 11),
        img_size: int = 448,
        r_list: tuple[int, ...] = (1, 3, 5),
        interval_ratio: float = 0.3,
        sigma: float = 4.0,
        use_rscin: bool = True,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layers = list(layers)
        self.img_size = img_size
        self.r_list = r_list
        self.interval_ratio = interval_ratio
        self.sigma = sigma
        self.use_rscin = use_rscin

        self.model = timm.create_model(
            backbone,
            pretrained=True,
            dynamic_img_size=True,
        ).to(self.device).eval()

        patch_size = self.model.patch_embed.patch_size[0]
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.grid_size = img_size // patch_size

    @torch.inference_mode()
    def extract_patch_embeddings(self, dataloader) -> torch.Tensor:
        """Extracts multi-layer L2-normalized patch embeddings for all unlabeled images.

        Returns:
            Tensor of shape (M, N_patches, D) on self.device.
        """
        all_feats = []
        for batch in dataloader:
            images = batch["image"].to(self.device)
            intermediates = self.model.forward_intermediates(
                images,
                indices=self.layers,
                return_prefix_tokens=False,
                norm=True,
                stop_early=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            normed = [F.normalize(f, p=2, dim=-1) for f in intermediates]
            combined = F.normalize(torch.cat(normed, dim=-1), p=2, dim=-1)
            all_feats.append(combined)

        return torch.cat(all_feats, dim=0)

    def _lnamd(self, patch_tokens: torch.Tensor, r: int) -> torch.Tensor:
        """Local Neighborhood Aggregation with degree r x r."""
        if r == 1:
            return patch_tokens

        m, _, dim = patch_tokens.shape
        g = self.grid_size
        # (M, N, D) -> (M, D, G, G)
        grid = patch_tokens.transpose(1, 2).reshape(m, dim, g, g)
        pooled = F.avg_pool2d(grid, kernel_size=r, stride=1, padding=r // 2)
        pooled = pooled.reshape(m, dim, g * g).transpose(1, 2)
        return F.normalize(pooled, p=2, dim=-1)

    @torch.inference_mode()
    def _mutual_scoring(self, feats: torch.Tensor) -> torch.Tensor:
        """Computes patch-level anomaly scores across an unlabeled set of M images.

        Args:
            feats: (M, N, D) L2-normalized patch features.
        Returns:
            patch_scores: (M, N) anomaly scores.
        """
        m, n, _ = feats.shape
        if m < 2:
            raise ValueError("MuSc requires at least 2 unlabeled images in the batch.")

        # dist_matrix[i, j, p] = min cosine distance from patch p in image i to image j
        dist_matrix = torch.full((m, m, n), float("inf"), device=feats.device, dtype=feats.dtype)

        # Exploit symmetry S_ij = S_ji^T to halve matrix multiplications
        for i in range(m):
            fi = feats[i]  # (N, D)
            for j in range(i + 1, m):
                sim = torch.matmul(fi, feats[j].T)  # (N_i, N_j)
                dist_matrix[i, j] = 1.0 - sim.max(dim=1).values
                dist_matrix[j, i] = 1.0 - sim.max(dim=0).values

        # Interval Average (IA): mean of lowest k% mutual distances (excluding self = inf)
        k = max(1, int(round((m - 1) * self.interval_ratio)))
        sorted_dists, _ = torch.sort(dist_matrix, dim=1)  # (M, M, N)
        patch_scores = sorted_dists[:, :k, :].mean(dim=1)  # (M, N)
        return patch_scores

    @staticmethod
    def _rscin(
        image_scores: np.ndarray,
        patch_tokens: torch.Tensor,
        k_neighbors: int = 3,
        alpha: float = 0.25,
    ) -> np.ndarray:
        """Re-scoring with Constrained Image-level Neighborhood."""
        img_embeds = F.normalize(patch_tokens.mean(dim=1), p=2, dim=-1)  # (M, D)
        sim_mat = (img_embeds @ img_embeds.T).cpu().numpy()
        np.fill_diagonal(sim_mat, -np.inf)

        m = len(image_scores)
        k = min(k_neighbors, m - 1)
        rescored = image_scores.copy()
        for i in range(m):
            nn_idx = np.argsort(sim_mat[i])[-k:]
            weights = np.clip(sim_mat[i, nn_idx], 0.0, 1.0)
            if weights.sum() > 0:
                weights = weights / weights.sum()
                neighbor_score = float(np.dot(weights, image_scores[nn_idx]))
                rescored[i] = (1.0 - alpha) * image_scores[i] + alpha * neighbor_score
        return rescored

    def predict(self, dataloader) -> tuple[np.ndarray, np.ndarray]:
        """Runs zero-shot MuSc over an unlabeled test DataLoader."""
        base_feats = self.extract_patch_embeddings(dataloader)  # (M, N, D)
        m = base_feats.shape[0]

        scale_maps = []
        for r in self.r_list:
            agg_feats = self._lnamd(base_feats, r=r)
            patch_scores = self._mutual_scoring(agg_feats)  # (M, N)
            scale_maps.append(patch_scores.reshape(m, self.grid_size, self.grid_size))

        # Average anomaly maps across LNAMD neighborhood scales
        patch_maps = torch.stack(scale_maps, dim=0).mean(dim=0).unsqueeze(1)  # (M, 1, G, G)
        upsampled = F.interpolate(
            patch_maps,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).cpu().numpy()

        anomaly_maps = np.stack(
            [gaussian_filter(amap, sigma=self.sigma) for amap in upsampled],
            axis=0,
        )
        image_scores = anomaly_maps.reshape(m, -1).max(axis=1)

        if self.use_rscin and m > 3:
            image_scores = self._rscin(image_scores, base_feats)

        return image_scores, anomaly_maps
