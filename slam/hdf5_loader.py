"""
HDF5 exploration log reader.

Schema from logs/run.h5:
  front_frames/data        (N,)    RGBA JPEG bytes per frame
  front_frames/timestamps  (N,)    float64 Unix timestamps
  rpms                     (M,)    structured: front_left, front_right, rear_left, rear_right, t
  accels                   (M,)    structured: x, y, z [g-units], t
  gyros                    (M,)    structured: x, y, z, t
  mags                     (M,)    structured: x, y, z, t
  controls                 (K,)    structured: timestamp, linear, angular
  telemetry                (N,)    structured: timestamp, orientation, speed, ...

N ≈ 1198 frames @ 9.7 fps over ~124 s
M ≈ 5990 IMU/RPM samples @ ~48 Hz
"""
from __future__ import annotations

import io
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def load(path: str) -> dict:
    """
    Load all datasets from an HDF5 exploration log.

    Returns a dict with keys:
        frames       : (N, H, W, 3) uint8 RGB array
        frame_ts     : (N,) float64 Unix timestamps
        rpms         : structured array with fields front_left/right, rear_left/right, t
        accels       : structured array with fields x, y, z [g], t
        gyros        : structured array with fields x, y, z, t
        mags         : structured array with fields x, y, z, t
        controls     : structured array with fields timestamp, linear, angular
        telemetry    : structured array with all telemetry fields
    """
    with h5py.File(path, "r") as f:
        frame_ts = f["front_frames/timestamps"][:]
        raw_frames = f["front_frames/data"][:]
        rpms = f["rpms"][:]
        accels = f["accels"][:]
        gyros = f["gyros"][:]
        mags = f["mags"][:]
        controls = f["controls"][:]
        telemetry = f["telemetry"][:]

    # Decode RGBA JPEG bytes → RGB numpy arrays
    frames = np.stack([
        np.array(Image.open(io.BytesIO(bytes(raw))).convert("RGB"))
        for raw in raw_frames
    ])  # (N, H, W, 3) uint8

    return dict(
        frames=frames,
        frame_ts=frame_ts,
        rpms=rpms,
        accels=accels,
        gyros=gyros,
        mags=mags,
        controls=controls,
        telemetry=telemetry,
    )


def mean_rpm_per_frame(rpms: np.ndarray, frame_ts: np.ndarray) -> np.ndarray:
    """
    Interpolate mean wheel RPM (average of 4 wheels, signed) at each camera frame timestamp.

    Negative RPM = reverse. We take the mean of all four wheels as net forward speed.
    Returns (N,) float32.

    Note: frame timestamps and RPM timestamps may have a clock offset (observed ~4 h / UTC vs EDT).
    We normalise both to relative time (t - t0) before interpolating so the 124-second
    trajectories line up correctly regardless of absolute clock difference.
    """
    rpm_t_rel   = rpms["t"] - rpms["t"][0]
    frame_t_rel = frame_ts  - frame_ts[0]
    mean_rpm = (
        rpms["front_left"].astype(np.float32)
        + rpms["front_right"].astype(np.float32)
        + rpms["rear_left"].astype(np.float32)
        + rpms["rear_right"].astype(np.float32)
    ) / 4.0
    return np.interp(frame_t_rel, rpm_t_rel, mean_rpm).astype(np.float32)


def dump_frames(frames: np.ndarray, out_dir: str, ext: str = "jpg") -> list[str]:
    """
    Write RGB frames to disk as image files (DPVO expects an image folder).
    Returns list of file paths.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(frames):
        p = str(out / f"{i:06d}.{ext}")
        Image.fromarray(frame).save(p)
        paths.append(p)
    return paths
