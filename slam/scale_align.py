"""
Align DPV-SLAM's relative-scale trajectory to metric scale using wheel-RPM odometry.

The HDF5 log stores motor RPM alongside camera frames. We convert RPM → meters
traveled, then fit a global scale factor to the DPVO trajectory length via OLS.
DA3 metric depth is used as a secondary cross-check.
"""
import numpy as np


WHEEL_RADIUS_M = 0.033  # EarthRover Mini+ wheel radius (m) — verify against hardware


def rpm_to_meters(rpm_log: np.ndarray, dt_s: float) -> np.ndarray:
    """
    Convert per-frame average wheel RPM to cumulative meters traveled.

    Args:
        rpm_log: (N,) array of mean wheel RPM (average of 4 wheels)
        dt_s:    time step between frames in seconds
    Returns:
        (N,) cumulative distance in meters
    """
    rev_per_step = rpm_log * dt_s / 60.0
    dist_per_step = rev_per_step * 2 * np.pi * WHEEL_RADIUS_M
    return np.cumsum(dist_per_step)


def fit_scale(dpvo_poses: np.ndarray, odometry_meters: np.ndarray) -> float:
    """
    Fit a global scale factor s such that s * ||dpvo_translations|| ≈ odometry_meters.

    Args:
        dpvo_poses:       (N, 4, 4) camera-to-world poses from DPV-SLAM
        odometry_meters:  (N,) cumulative meters from rpm_to_meters()
    Returns:
        scale: float scalar
    """
    translations = dpvo_poses[:, :3, 3]
    dpvo_dist = np.linalg.norm(np.diff(translations, axis=0), axis=1).cumsum()
    # OLS: minimize ||s * dpvo_dist - odo||^2
    scale = float(np.dot(dpvo_dist, odometry_meters[1:]) / np.dot(dpvo_dist, dpvo_dist))
    return scale


def apply_scale(dpvo_poses: np.ndarray, scale: float) -> np.ndarray:
    """Scale the translation component of all poses."""
    scaled = dpvo_poses.copy()
    scaled[:, :3, 3] *= scale
    return scaled
