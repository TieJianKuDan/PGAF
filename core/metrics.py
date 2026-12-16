"""Depth evaluation shared by single-frame and batch experiments."""
import numpy as np


def edge_mask(gt: np.ndarray) -> np.ndarray:
    import cv2
    scaled = (gt - gt.min()) / max(float(gt.max() - gt.min()), 1e-6)
    return cv2.Canny((scaled * 255).astype(np.uint8), 50, 150) > 0


def evaluate(depth: np.ndarray, gt: np.ndarray, edges=None) -> dict:
    valid = np.isfinite(gt) & np.isfinite(depth) & (gt > 0)
    if not valid.any():
        raise ValueError("No valid ground-truth pixels")
    error = np.abs(depth - gt)
    relative = error[valid] / gt[valid]
    result = {"mae": float(error[valid].mean()),
              "inlier_0.2pct": float(100 * (relative < 0.002).mean()),
              "inlier_0.5pct": float(100 * (relative < 0.005).mean()),
              "inlier_1pct": float(100 * (relative < 0.01).mean()),
              "outlier_1m": float((error[valid] > 1.0).mean())}
    if edges is not None:
        for name, mask in (("edge_mae", valid & edges), ("nonedge_mae", valid & ~edges)):
            result[name] = float(error[mask].mean()) if mask.any() else float("nan")
    return result
