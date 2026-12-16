"""Frame distribution and resumable CSV output."""
import csv
from pathlib import Path
import time

import numpy as np

from ours.core.config import SensorConfig
from ours.core.metrics import edge_mask, evaluate
from .ablation import run_frame
from .io import frame_files, load_histogram

FIELDS = ("frame", "mae", "inlier_0.2pct", "inlier_0.5pct", "inlier_1pct",
          "outlier_1m", "edge_mae", "nonedge_mae")


def completed_frames(path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {row["frame"] for row in csv.DictReader(f) if row.get("frame")}


def run_batch(root, output, levels, config, get_prior, *, sigma_mode="legacy",
              worker=0, workers=1, fail_fast=False):
    if workers < 1 or not 0 <= worker < workers:
        raise ValueError("Require 0 <= worker < workers")
    frames = sorted(p for p in Path(root).glob("f*") if p.is_dir())
    if not frames:
        raise FileNotFoundError(f"No frame directories in {root}")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_w{worker}" if workers > 1 else ""
    paths = {level: out / f"{level}{suffix}.csv" for level in levels}
    done = {level: completed_frames(path) for level, path in paths.items()}
    failures = 0
    for frame in frames[worker::workers]:
        missing = [level for level in levels if frame.name not in done[level]]
        if not missing:
            continue
        start = time.monotonic()
        try:
            hist_path, cfg_path, gt_path = frame_files(frame)
            sensor = SensorConfig.from_yaml(cfg_path, sigma_mode=sigma_mode)
            gt = np.load(gt_path).astype(np.float32)
            predictions = run_frame(load_histogram(hist_path), sensor, config, missing, get_prior)
            edges = edge_mask(gt)
            for level, depth in predictions.items():
                row = {"frame": frame.name, **evaluate(depth, gt, edges)}
                path = paths[level]
                header = not path.exists() or path.stat().st_size == 0
                with path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    if header:
                        writer.writeheader()
                    writer.writerow(row)
                done[level].add(frame.name)
            print(f"{frame.name} {time.monotonic() - start:.1f}s", flush=True)
        except Exception as exc:
            failures += 1
            print(f"{frame.name} failed: {exc!r}", flush=True)
            if fail_fast:
                raise
    return failures
