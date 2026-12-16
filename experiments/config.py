"""Load and validate the YAML settings for a reconstruction experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from ..core.config import FusionConfig
from .ablation import ALL_LEVELS


@dataclass(frozen=True)
class DataPaths:
    single_dir: Path | None = None
    batch_root: Path | None = None
    output_dir: Path = Path("results")
    histogram: Path | None = None
    sensor_config: Path | None = None
    ground_truth: Path | None = None
    prior: Path | None = None


@dataclass(frozen=True)
class PriorConfig:
    backend: str = "dav2"
    source: Path = Path("mono/Depth-Anything-V2")
    checkpoint: Path = Path("mono/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth")
    encoder: str = "vitl"
    input_size: int = 256
    filter_sigma_scale: float = 2.0
    cache_dir: Path | None = None


@dataclass(frozen=True)
class BatchConfig:
    worker: int = 0
    workers: int = 1
    fail_fast: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "single"
    levels: tuple[str, ...] = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
    data: DataPaths = field(default_factory=DataPaths)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)


def load_experiment(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        values = yaml.safe_load(f)
    if not isinstance(values, dict):
        raise ValueError("Experiment YAML must contain a mapping")
    values = dict(values)

    def section(name, cls, path_fields=()):
        raw = values.pop(name, {})
        if not isinstance(raw, dict):
            raise ValueError(f"{name} must be a mapping")
        raw = dict(raw)
        defaults = cls()
        for key in path_fields:
            value = raw.get(key, getattr(defaults, key))
            if value is not None:
                p = Path(value).expanduser()
                raw[key] = (path.parent / p).resolve() if not p.is_absolute() else p.resolve()
        return cls(**raw)

    data = section("data", DataPaths, DataPaths.__dataclass_fields__)
    fusion = section("fusion", FusionConfig)
    prior = section("prior", PriorConfig, ("source", "checkpoint", "cache_dir"))
    batch = section("batch", BatchConfig)
    levels = values.pop("levels", ExperimentConfig.levels)
    if not isinstance(levels, (list, tuple)) or not levels:
        raise ValueError("levels must be a nonempty list")
    cfg = ExperimentConfig(levels=tuple(dict.fromkeys(levels)), data=data, fusion=fusion,
                           prior=prior, batch=batch, **values)
    if cfg.mode not in ("single", "batch"):
        raise ValueError("Invalid mode")
    if set(cfg.levels) - set(ALL_LEVELS):
        raise ValueError(f"Unknown levels: {set(cfg.levels) - set(ALL_LEVELS)}")
    if (fusion.radius < 0 or fusion.search_w < 0 or fusion.sigma_w <= 0 or fusion.n0 <= 0
            or fusion.filter_sigma_bins <= 0
            or not 0 <= fusion.rho_floor <= 1 or not 0 <= fusion.background_percentile <= 100
            or fusion.peak_radius < 0 or fusion.signal_factor <= 0):
        raise ValueError("Invalid fusion parameters")
    if fusion.depth_mode not in ("legacy", "center") or fusion.peak_method not in ("centroid", "gauss"):
        raise ValueError("Invalid depth_mode or peak_method")
    if (prior.backend not in ("dav2", "zip") or prior.encoder not in ("vits", "vitb", "vitl")
            or prior.input_size <= 0 or prior.filter_sigma_scale <= 0):
        raise ValueError("Invalid prior settings")
    if batch.workers < 1 or not 0 <= batch.worker < batch.workers:
        raise ValueError("Require 0 <= worker < workers")
    if cfg.mode == "batch" and not data.batch_root:
        raise ValueError("Set data.batch_root for batch mode")
    if cfg.mode == "single" and not data.single_dir and not (data.histogram and data.sensor_config):
        raise ValueError("Set data.single_dir or both data.histogram and data.sensor_config")
    return cfg


def save_experiment(cfg, output):
    """Save resolved settings and prevent resuming with different parameters."""
    def plain(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(v) for v in value]
        return value

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    suffix = f"_w{cfg.batch.worker}" if cfg.mode == "batch" and cfg.batch.workers > 1 else ""
    path = output / f"experiment{suffix}.yaml"
    settings = plain(asdict(cfg))
    if path.exists():
        with path.open(encoding="utf-8") as f:
            if yaml.safe_load(f) != settings:
                raise ValueError(f"Settings differ from {path}. Choose a new output directory.")
    else:
        with path.open("x", encoding="utf-8") as f:
            yaml.safe_dump(settings, f, allow_unicode=True, sort_keys=False)
