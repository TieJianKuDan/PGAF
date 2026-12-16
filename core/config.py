"""Shared sensor and reconstruction settings."""
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SensorConfig:
    depth_min: float
    depth_max: float
    trials: int
    sigma_bins: float
    bins: int

    @classmethod
    def from_yaml(cls, path: Path, *, sigma_mode: str = "legacy"):
        with Path(path).open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        sensor = cfg["RX"]["sensor"]
        laser = cfg["TX"]["laser"]
        dmin, dmax = map(float, sensor["depth_range"])
        bins = int(sensor["tdc_bins"])
        trials = max(round(float(laser["rep_rate"]) / float(sensor["fps"])), 1)
        if sigma_mode == "legacy":
            # Historical read_eff_sigma used the fine simulation time step
            # and treated jitter as a standard deviation.
            dt = float(sensor["t_res"])
            pulse = float(laser["pulse_fwhm"]) / 2.355 / dt
            jitter = float(cfg.get("jitter", 0.0)) / dt
        elif sigma_mode == "tdc":
            dt = 2.0 * (dmax - dmin) / 2.99e8 / bins
            pulse = float(laser["pulse_fwhm"]) / 2.35482 / dt
            jitter = float(cfg.get("jitter", 0.0)) / (12.0 ** 0.5) / dt
        else:
            raise ValueError(f"Unknown sigma mode: {sigma_mode}")
        if dmax <= dmin or bins < 2:
            raise ValueError("Invalid depth range or bin count")
        return cls(dmin, dmax, trials, (pulse ** 2 + jitter ** 2) ** 0.5, bins)


@dataclass(frozen=True)
class FusionConfig:
    radius: int = 6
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
