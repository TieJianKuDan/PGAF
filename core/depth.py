"""Peak extraction and depth conversion."""
import numpy as np
from scipy import ndimage as ndi


def matched_filter(hist: np.ndarray, sigma: float) -> np.ndarray:
    return ndi.gaussian_filter1d(hist, sigma=sigma, axis=2, mode="wrap").astype(np.float32)


def peak_centroid(hist: np.ndarray, radius: int = 2) -> np.ndarray:
    n = hist.shape[2]
    peak = hist.argmax(axis=2)
    out = peak.astype(np.float32)
    for y, x in np.ndindex(peak.shape):
        lo, hi = max(0, int(peak[y, x]) - radius), min(n, int(peak[y, x]) + radius + 1)
        weights = hist[y, x, lo:hi]
        total = float(weights.sum())
        if total > 0:
            out[y, x] = np.dot(np.arange(lo, hi, dtype=np.float32), weights) / total
    return out


def peak_gaussian_fit(hist: np.ndarray, peak: np.ndarray, radius: int = 5) -> np.ndarray:
    out = peak.astype(np.float32).copy()
    for y, x in np.ndindex(peak.shape):
        i = int(peak[y, x])
        lo, hi = max(0, i - radius), min(hist.shape[2], i + radius + 1)
        b = np.arange(lo, hi, dtype=np.float64)
        v = hist[y, x, lo:hi].astype(np.float64)
        v = np.maximum(v - np.percentile(v, 10), 0)
        if v.sum() < 1e-10:
            continue
        mu = float(np.dot(b, v) / v.sum())
        use = v > 1e-10 * v.max()
        if use.sum() >= 3:
            a, slope, _ = np.linalg.lstsq(
                np.stack((b[use] ** 2, b[use], np.ones(use.sum())), axis=1),
                np.log(v[use]), rcond=None)[0]
            if a < -1e-10:
                sigma2 = -0.5 / a
                fitted = slope * sigma2
                if lo <= fitted < hi and sigma2 < 400:
                    mu = float(fitted)
        out[y, x] = mu
    return out


def bins_to_depth(bins: np.ndarray, n_bins: int, dmin: float, dmax: float,
                  mode: str = "legacy") -> np.ndarray:
    bins = np.asarray(bins, dtype=np.float32)
    if mode == "legacy":
        return (dmin + bins / max(n_bins - 1, 1) * (dmax - dmin)).astype(np.float32)
    if mode == "center":
        return (dmin + (bins + 0.5) * ((dmax - dmin) / n_bins)).astype(np.float32)
    raise ValueError(f"Unknown depth mode: {mode}")


def remove_outliers(depth: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    if threshold <= 0:
        return depth
    median = ndi.median_filter(depth, size=3)
    return np.where(np.abs(depth - median) > threshold, median, depth).astype(np.float32)


def depth_from_hist(hist, sensor, config, *, filter_sigma=None):
    sigma = config.filter_sigma_bins if filter_sigma is None else filter_sigma
    smoothed = matched_filter(hist, sigma)
    if config.peak_method == "centroid":
        peak = peak_centroid(smoothed, config.peak_radius)
    elif config.peak_method == "gauss":
        peak = peak_gaussian_fit(smoothed, smoothed.argmax(axis=2))
    else:
        raise ValueError(f"Unknown peak method: {config.peak_method}")
    depth = bins_to_depth(np.clip(peak, 0, sensor.bins - 1), sensor.bins,
                          sensor.depth_min, sensor.depth_max, config.depth_mode)
    return remove_outliers(depth, config.outlier_threshold)
