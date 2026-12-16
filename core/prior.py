"""Monocular inference and calibration to histogram bin coordinates."""
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np

from .depth import matched_filter, peak_centroid


def reflectance_image(hist):
    import cv2
    intensity = np.log1p(hist.sum(axis=2).astype(np.float32))
    # Keep the historical normalization for reproducibility.
    intensity = (intensity - intensity.min()) / max(float(intensity.max()), 1e-6)
    gray = np.uint8(np.clip(intensity * 255, 0, 255))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@lru_cache(maxsize=2)
def _load_dav2(source_dir: str, checkpoint: str, encoder: str, device: str):
    import sys
    import torch
    sys.path.insert(0, source_dir)
    from depth_anything_v2.dpt import DepthAnythingV2
    configs = {
        "vits": (64, [48, 96, 192, 384]),
        "vitb": (128, [96, 192, 384, 768]),
        "vitl": (256, [256, 512, 1024, 1024]),
    }
    features, channels = configs[encoder]
    model = DepthAnythingV2(encoder=encoder, features=features, out_channels=channels)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def calibrate_prior(relative, hist, pulse_sigma_bins, filter_sigma_scale):
    """Fit the historical quadratic mapping using rough histogram peaks."""
    rough = peak_centroid(matched_filter(hist, pulse_sigma_bins * filter_sigma_scale)).reshape(-1).astype(np.float64)
    x = -np.asarray(relative, dtype=np.float64).reshape(-1)
    x = (x - x.mean()) / max(float(x.std()), 1e-6)
    coef = np.linalg.lstsq(np.stack((x * x, x, np.ones_like(x)), axis=1), rough, rcond=None)[0]
    prior = coef[0] * x * x + coef[1] * x + coef[2]
    return np.clip(prior, 0, hist.shape[2] - 1).reshape(hist.shape[:2]).astype(np.float32)


def build_prior(hist, *, pulse_sigma_bins, filter_sigma_scale, source_dir, checkpoint, encoder="vitl", device="cpu",
                input_size=256, cache_dir=None, backend="dav2"):
    import torch
    source_dir, checkpoint = Path(source_dir).resolve(), Path(checkpoint).resolve()
    cache = None
    if cache_dir is not None:
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(hist).view(np.uint8))
        digest.update(str((hist.shape, source_dir, checkpoint, checkpoint.stat().st_mtime_ns,
                           backend, encoder, input_size, pulse_sigma_bins, filter_sigma_scale, "quadratic-v3")).encode())
        cache = Path(cache_dir) / (digest.hexdigest() + ".npy")
        if cache.is_file():
            return np.load(cache).astype(np.float32)
    if backend == "dav2":
        model = _load_dav2(str(source_dir), str(checkpoint), encoder, device)
        with torch.inference_mode():
            relative = model.infer_image(reflectance_image(hist), input_size=input_size)
    elif backend == "zip":
        import sys
        sys.path.insert(0, str(source_dir))
        from zipdepth.inference.predictor import DepthInference
        predictor = DepthInference(checkpoint_path=str(checkpoint), variant="base",
                                   device=device, input_size=input_size, upsample_unfold=True)
        with torch.inference_mode():
            relative = predictor.infer_image(reflectance_image(hist))
    else:
        raise ValueError(f"Unknown prior backend: {backend}")
    prior = calibrate_prior(relative, hist, pulse_sigma_bins, filter_sigma_scale)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, prior)
    return prior
