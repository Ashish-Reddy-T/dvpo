"""
DA3-METRIC-LARGE depth estimation runner.

For each keyframe, produces:
  prediction.depth      — (H, W) metric depth in meters
  prediction.intrinsics — (4,) [fx, fy, cx, cy]
  prediction.conf       — (H, W) confidence in [0, 1]; low on textureless surfaces

Uses DA3-METRIC-LARGE weights (Apache-2.0). Do NOT load DA3-GIANT/LARGE-standard
weights — those are CC-BY-NC.
"""
import sys
from pathlib import Path

DA3_ROOT = Path(__file__).resolve().parents[1] / "REPOS" / "Depth-Anything-3"
sys.path.insert(0, str(DA3_ROOT / "src"))


def load_model(device: str = "cuda"):
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained("depth-anything/DA3-Metric-Large")
    return model.to(device).eval()


def run_batch(model, frames: list, device: str = "cuda", conf_threshold: float = 0.3) -> list:
    """
    Run DA3 on a list of RGB frames (np.ndarray HxWx3, uint8).

    Returns list of Prediction objects. Low-confidence pixels
    (pred.conf < conf_threshold) should be masked before 3D projection.
    """
    import torch
    from torchvision.transforms.functional import to_tensor
    predictions = []
    for frame in frames:
        img = to_tensor(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(img)
        predictions.append(pred)
    return predictions
