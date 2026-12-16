"""Shared sensor and reconstruction settings."""
from dataclasses import dataclass
import math
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SensorConfig:
    depth_min: float
    depth_max: float
    trials: int
    pulse_sigma_bins: float
    bins: int
    effective_sigma_bins: float

    @classmethod
    def from_yaml(cls, path: Path):
        with Path(path).open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sensor = cfg["RX"]["sensor"]
        laser = cfg["TX"]["laser"]
        dmin, dmax = map(float, sensor["depth_range"])
        bins = int(sensor["tdc_bins"])
        trials = max(round(float(laser["rep_rate"]) / float(sensor["fps"])), 1)
        if dmax <= dmin or bins < 2:
            raise ValueError("Invalid depth range or bin count")
        # Convert the Gaussian pulse and uniform jitter widths to TDC bins.
        dt = 2.0 * (dmax - dmin) / 2.99e8 / bins
        pulse_sigma = float(laser["pulse_fwhm"]) / math.sqrt(8 * math.log(2)) / dt
        jitter = float(cfg.get("jitter", 0.0))
        if pulse_sigma <= 0 or jitter < 0:
            raise ValueError("pulse_fwhm must be positive and jitter nonnegative")
        effective_sigma = math.hypot(pulse_sigma, jitter / (math.sqrt(12) * dt))
        return cls(dmin, dmax, trials, pulse_sigma, bins, effective_sigma)


@dataclass(frozen=True)
class FusionConfig:
    radius: int = 6
    filter_sigma_bins: float = 5.0
    sigma_w: float = 16.0
    rho_floor: float = 0.3
    search_w: int = 5
    n0: float = 50.0
    signal_factor: float = 4.0
    background_percentile: float = 20.0
    peak_radius: int = 2
    peak_method: str = "centroid"
    outlier_threshold: float = 0.5
    depth_mode: str = "legacy"
    device: str = "auto"
    use_strength: bool = True
