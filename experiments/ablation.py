"""Definitions of the L0–L6 ablation and a single-frame pipeline."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from ours.core.depth import bins_to_depth, depth_from_hist
from ours.core.fusion import fuse
from ours.core.preprocessing import coates_correction, signal_counts


@dataclass(frozen=True)
class Level:
    align: str
    geometry: bool = False
    match: bool = False
    strength: bool = False


LEVELS = {
    "L1": Level("none"),
    "L2": Level("none", strength=True),
    "L3": Level("global", strength=True),
    "L4": Level("prior", geometry=True),
    "L5": Level("prior", geometry=True, match=True, strength=True),
    "L6": Level("search", geometry=True, match=True, strength=True),
}
ALL_LEVELS = ("prior", "L0_raw", "L0", *LEVELS)


def run_frame(hist, sensor, config, levels, get_prior):
    hist = np.asarray(hist, dtype=np.float32)
    if hist.ndim != 3 or hist.shape[2] != sensor.bins:
        raise ValueError(f"Expected (H,W,{sensor.bins}) histogram, got {hist.shape}")
    if not np.isfinite(hist).all() or np.any(hist < 0):
        raise ValueError("Histogram must be finite and nonnegative")
    unknown = set(levels) - set(ALL_LEVELS)
    if unknown:
        raise ValueError(f"Unknown levels: {sorted(unknown)}")
    need_prior = bool(set(levels) & {"prior", "L4", "L5", "L6"})
    prior = get_prior(hist, sensor) if need_prior else None
    if prior is not None and prior.shape != hist.shape[:2]:
        raise ValueError("Prior shape does not match histogram")
    if prior is not None:
        # Match the historical pipeline for every level that uses a prior.
        prior = ndi.median_filter(prior, size=3)
    corrected = coates_correction(hist, sensor.trials)
    strength = signal_counts(hist, sensor.effective_sigma_bins, config.signal_factor,
                             config.background_percentile)
    results = {}
    for level in levels:
        if level == "prior":
            results[level] = bins_to_depth(prior, sensor.bins, sensor.depth_min,
                                           sensor.depth_max, config.depth_mode)
        elif level == "L0":
            results[level] = depth_from_hist(corrected, sensor, config, filter_sigma=sensor.effective_sigma_bins)
        elif level == "L0_raw":
            results[level] = depth_from_hist(hist, sensor, config, filter_sigma=sensor.effective_sigma_bins)
        else:
            fused, _ = fuse(corrected, prior, strength, LEVELS[level], config)
            results[level] = depth_from_hist(fused, sensor, config)
    return results
