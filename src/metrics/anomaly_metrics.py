import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import auc, roc_auc_score


def compute_aupro(
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """Computes Area Under the Per-Region Overlap (AUPRO) curve up to fpr_limit."""
    gt_binary = (gt_masks > 0).astype(np.uint8)
    neg_scores = pred_maps[gt_binary == 0]

    if neg_scores.size == 0 or gt_binary.sum() == 0:
        return 0.0

    # Concentrate thresholds in the low-FPR region [0, fpr_limit]
    low_t = float(np.quantile(neg_scores, max(0.0, 1.0 - fpr_limit * 1.1)))
    high_t = float(pred_maps.max())
    if high_t <= low_t:
        return 0.0

    thresholds = np.linspace(low_t, high_t, num_thresholds, dtype=np.float64)

    def _counts_ge_thresholds(scores: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(thresholds, scores, side="right")
        counts = np.bincount(idx, minlength=len(thresholds) + 1)
        return np.cumsum(counts[1:][::-1])[::-1]

    # Global FPR at each threshold
    fp_counts = _counts_ge_thresholds(neg_scores)
    fprs = fp_counts / float(neg_scores.size)

    # Per-region overlap averaged across all connected defect components
    region_overlaps = []
    for mask, amap in zip(gt_binary, pred_maps):
        if mask.sum() == 0:
            continue
        labeled, num_regions = connected_components(mask)
        for region_id in range(1, num_regions + 1):
            region_scores = amap[labeled == region_id]
            tp_counts = _counts_ge_thresholds(region_scores)
            region_overlaps.append(tp_counts / float(region_scores.size))

    if not region_overlaps:
        return 0.0

    pros = np.mean(region_overlaps, axis=0)

    # Reverse so FPR is non-decreasing (thresholds go high -> low)
    fprs = fprs[::-1]
    pros = pros[::-1]

    # Filter to [0, fpr_limit] and interpolate exact endpoint
    valid = fprs <= fpr_limit
    valid_fprs = fprs[valid]
    valid_pros = pros[valid]

    if valid_fprs.size == 0:
        return 0.0

    if valid_fprs[0] > 0.0:
        valid_fprs = np.concatenate([[0.0], valid_fprs])
        valid_pros = np.concatenate([[0.0], valid_pros])

    if valid_fprs[-1] < fpr_limit and np.any(~valid):
        pro_at_limit = float(np.interp(fpr_limit, fprs, pros))
        valid_fprs = np.concatenate([valid_fprs, [fpr_limit]])
        valid_pros = np.concatenate([valid_pros, [pro_at_limit]])

    return float(auc(valid_fprs, valid_pros) / fpr_limit)


def compute_metrics(
    gt_labels: np.ndarray,
    pred_scores: np.ndarray,
    gt_masks: np.ndarray,
    pred_maps: np.ndarray,
) -> dict[str, float]:
    image_auroc = float(roc_auc_score(gt_labels, pred_scores))
    pixel_auroc = float(roc_auc_score(gt_masks.ravel(), pred_maps.ravel()))
    aupro = compute_aupro(gt_masks, pred_maps, fpr_limit=0.3)
    return {
        "image_auroc": image_auroc,
        "pixel_auroc": pixel_auroc,
        "aupro": aupro,
    }
