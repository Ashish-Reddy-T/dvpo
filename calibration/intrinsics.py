"""
Camera intrinsics from DA3-METRIC-LARGE per-frame estimates.

During offline reconstruction, DA3 outputs a .intrinsics field (fx, fy, cx, cy)
for every keyframe. We average these across all keyframes and persist to YAML.
No physical checkerboard session required.
"""
import numpy as np
import yaml
from pathlib import Path


def extract_da3_intrinsics(predictions: list) -> dict:
    """
    Average DA3 per-frame intrinsics over all keyframe predictions.

    Args:
        predictions: list of DA3 Prediction objects (each has .intrinsics)
    Returns:
        dict with keys fx, fy, cx, cy (all floats, pixel units)
    """
    keys = ["fx", "fy", "cx", "cy"]
    stacked = {k: [] for k in keys}
    for pred in predictions:
        intr = pred.intrinsics  # expected shape (4,) or dict
        for i, k in enumerate(keys):
            stacked[k].append(float(intr[i]) if hasattr(intr, "__len__") else getattr(intr, k))
    return {k: float(np.mean(v)) for k, v in stacked.items()}


def save(intrinsics: dict, path: str = "calibration/intrinsics.yaml") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(intrinsics, f)


def load(path: str = "calibration/intrinsics.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
