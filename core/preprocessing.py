"""First-photon correction and signal-strength estimation."""
import numpy as np


def coates_correction(hist: np.ndarray, trials: int) -> np.ndarray:
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum(axis=2, keepdims=True)
    # Retain the historical one-count margin for saturated pixels.
    effective_trials = np.maximum(float(trials), total + 1.0)
    inclusive = np.cumsum(hist, axis=2)
    exclusive = np.concatenate((np.zeros_like(inclusive[..., :1]), inclusive[..., :-1]), axis=2)
    flux = np.log(np.maximum(effective_trials - exclusive, 1e-12)
                  / np.maximum(effective_trials - inclusive, 1e-12))
    return np.maximum(flux, 0.0).astype(np.float32)


def signal_counts(hist: np.ndarray, sigma: float, factor: float = 4.0,
                  percentile: float = 20.0) -> np.ndarray:
    """Estimate counts above the background in a circular window around the peak."""
    hist = np.asarray(hist)
    baseline = np.percentile(hist, percentile, axis=2)
    signal = np.maximum(hist - baseline[..., None], 0.0)
    peak = signal.argmax(axis=2)
    bins = np.arange(hist.shape[2])
    distance = np.abs(bins[None, None, :] - peak[..., None])
    distance = np.minimum(distance, hist.shape[2] - distance)
    return (signal * (distance <= int(np.ceil(factor * sigma)))).sum(axis=2).astype(np.float32)
