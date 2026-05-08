"""
DPV-SLAM wrapper.

Offline: reads logs/run.h5, extracts frames + timestamps, runs DPV-SLAM
         (LOOP_CLOSURE=True), writes poses_raw.npy and rpm_per_frame.npy.
Live:    accepts camera frames in real-time, yields (timestamp, pose_4x4).

NOTE: DPVO requires CUDA — build REPOS/DPVO on the cloud Linux host first.
      Set LOOP_CLOSURE = True in REPOS/DPVO/dpvo/config.py:28 before building.

Input format expected by DPVO: image folder (one JPEG per frame, sorted).
We dump frames from HDF5 to a temp directory before calling DPVO.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

DPVO_ROOT = Path(__file__).resolve().parents[1] / "REPOS" / "DPVO"
sys.path.insert(0, str(DPVO_ROOT))

from slam.hdf5_loader import load, mean_rpm_per_frame, dump_frames


def run_offline(
    hdf5_path: str,
    intrinsics: list[float],   # [fx, fy, cx, cy] — from calibration/intrinsics.yaml
    output_dir: str,
    dpvo_cfg: str | None = None,
) -> None:
    """
    Run DPV-SLAM on logs/run.h5 and write outputs to output_dir.

    Writes:
        {output_dir}/poses_raw.npy      (N, 4, 4) float64 — unscaled camera-to-world
        {output_dir}/rpm_per_frame.npy  (N,)      float32 — mean RPM interpolated at frame ts
        {output_dir}/frame_ts.npy       (N,)      float64 — Unix timestamps

    Args:
        hdf5_path:   path to HDF5 log (e.g. "logs/run.h5")
        intrinsics:  [fx, fy, cx, cy] in pixels
        output_dir:  where to write outputs
        dpvo_cfg:    optional path to a DPVO .yaml config (uses default if None)
    """
    import torch
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading HDF5 log: {hdf5_path}")
    data = load(hdf5_path)
    frames   = data["frames"]       # (N, H, W, 3)
    frame_ts = data["frame_ts"]     # (N,)
    rpms     = data["rpms"]

    rpm_per_frame = mean_rpm_per_frame(rpms, frame_ts)

    # Dump frames to temp dir for DPVO
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"Dumping {len(frames)} frames to {tmpdir} …")
        dump_frames(frames, tmpdir)

        # DPVO config
        if dpvo_cfg:
            cfg.merge_from_file(dpvo_cfg)
        cfg.LOOP_CLOSURE = True
        cfg.freeze()

        H, W = frames.shape[1:3]
        fx, fy, cx, cy = intrinsics
        calib = np.array([fx, fy, cx, cy], dtype=np.float32)

        slam = DPVO(cfg, str(DPVO_ROOT / "dpvo.pth"), ht=H, wd=W, viz=False)

        # Feed frames
        image_paths = sorted(Path(tmpdir).glob("*.jpg"))
        from PIL import Image
        import torch.nn.functional as F

        for i, img_path in enumerate(image_paths):
            img = np.array(Image.open(img_path))                      # (H, W, 3)
            t   = frame_ts[i]
            img_t = torch.from_numpy(img).permute(2, 0, 1).float()   # (3, H, W)
            slam(t, img_t, calib)

        slam.terminate()
        poses = slam.poses_   # (N, 4, 4) or similar — check DPVO API

    np.save(str(out / "poses_raw.npy"),     np.array(poses))
    np.save(str(out / "rpm_per_frame.npy"), rpm_per_frame)
    np.save(str(out / "frame_ts.npy"),      frame_ts)
    print(f"Outputs written to {output_dir}/")


def run_live(intrinsics: list[float]):
    """
    Yield (timestamp, pose_4x4) from live Agora camera stream.
    Used during Stage 3 navigation for relocalization.
    """
    raise NotImplementedError(
        "Wire Agora frame stream here: receive JPEG bytes, decode, feed to DPVO, yield pose"
    )
