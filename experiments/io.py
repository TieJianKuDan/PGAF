"""Dataset file discovery and histogram loading."""
from pathlib import Path

import numpy as np


def load_histogram(path):
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            return loaded["hist"].copy()
        finally:
            loaded.close()
    return loaded


def find_file(directory, patterns, *, required=True):
    directory = Path(directory)
    for pattern in patterns:
        found = sorted(directory.glob(pattern))
        if found:
            return found[0]
    if required:
        raise FileNotFoundError(f"Missing {patterns} in {directory}")
    return None


def frame_files(directory):
    return (find_file(directory, ("histogram_*.npz", "histogram_*.npy")),
            find_file(directory, ("config_*.yaml", "config_*.yml")),
            find_file(directory, ("depth_*.npy",)))
