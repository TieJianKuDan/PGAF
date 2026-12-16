"""Run the experiment described in experiment.yaml."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from ours.core.config import SensorConfig
from ours.core.fusion import resolve_device
from ours.core.metrics import edge_mask, evaluate
from ours.core.prior import build_prior
from ours.experiments.config import load_experiment, save_experiment
from ours.experiments.ablation import run_frame
from ours.experiments.batch import run_batch
from ours.experiments.io import find_file, load_histogram


CONFIG_PATH = Path(__file__).with_name("experiment.yaml")


def main():
    cfg = load_experiment(CONFIG_PATH)
    data = cfg.data
    device = str(resolve_device(cfg.fusion.device))

    def get_prior(hist, sensor):
        if cfg.mode == "single" and data.prior is not None:
            return np.load(data.prior).astype(np.float32)
        return build_prior(hist, pulse_sigma_bins=sensor.pulse_sigma_bins,
                           filter_sigma_scale=cfg.prior.filter_sigma_scale,
                           source_dir=cfg.prior.source, checkpoint=cfg.prior.checkpoint,
                           encoder=cfg.prior.encoder, device=device, input_size=cfg.prior.input_size,
                           cache_dir=cfg.prior.cache_dir, backend=cfg.prior.backend)

    save_experiment(cfg, data.output_dir)
    if cfg.mode == "batch":
        failures = run_batch(data.batch_root, data.output_dir, cfg.levels, cfg.fusion, get_prior,
                             worker=cfg.batch.worker,
                             workers=cfg.batch.workers, fail_fast=cfg.batch.fail_fast)
        if failures:
            raise SystemExit(1)
        return

    folder = data.single_dir
    hist_path = data.histogram or find_file(folder, ("histogram_*.npz", "histogram_*.npy"))
    sensor_path = data.sensor_config or find_file(folder, ("config_*.yaml", "config_*.yml"))
    gt_path = data.ground_truth or (find_file(folder, ("depth_*.npy",), required=False) if folder else None)
    sensor = SensorConfig.from_yaml(sensor_path)
    gt = np.load(gt_path) if gt_path else None
    edges = edge_mask(gt) if gt is not None else None
    results = run_frame(load_histogram(hist_path), sensor, cfg.fusion, cfg.levels, get_prior)
    for level, depth in results.items():
        np.save(data.output_dir / f"{level}.npy", depth)
        print(level, evaluate(depth, gt, edges) if gt is not None else "Saved", flush=True)


if __name__ == "__main__":
    main()
