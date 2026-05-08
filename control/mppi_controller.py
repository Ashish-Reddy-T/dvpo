"""
MPPI motion controller for the EarthRover Mini+.

Wraps pytorch_mppi to produce (linear_vel, angular_vel) commands given:
  - current pose (from DPV-SLAM live)
  - next waypoint (from path_planner)
  - ~1.2 s round-trip Agora latency (accounted for via predictive rollouts)

The rover uses a differential-drive kinematic model.
"""
from __future__ import annotations

import torch
import numpy as np
from pytorch_mppi import MPPI


# EarthRover Mini+ approximate dynamics params — tune from observed behaviour
MAX_LINEAR_VEL  = 0.3   # m/s
MAX_ANGULAR_VEL = 1.0   # rad/s
LATENCY_S       = 1.2   # Agora round-trip; MPPI horizon must exceed this


def _dynamics(state: torch.Tensor, action: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
    """
    Differential-drive unicycle model.
    state:  (B, 3) — [x, y, theta]
    action: (B, 2) — [v, omega]
    """
    x, y, theta = state[:, 0], state[:, 1], state[:, 2]
    v, omega = action[:, 0], action[:, 1]
    x_new     = x     + v * torch.cos(theta) * dt
    y_new     = y     + v * torch.sin(theta) * dt
    theta_new = theta + omega * dt
    return torch.stack([x_new, y_new, theta_new], dim=1)


def _running_cost(state: torch.Tensor, goal_xy: torch.Tensor) -> torch.Tensor:
    """Penalise distance from goal."""
    return torch.norm(state[:, :2] - goal_xy, dim=1)


def build_controller(device: str = "cuda") -> MPPI:
    noise_sigma = torch.tensor([[0.1, 0.3]], device=device)
    return MPPI(
        dynamics=_dynamics,
        running_cost=_running_cost,
        nx=3,
        num_samples=1024,
        horizon=int(LATENCY_S / 0.1) + 5,   # horizon > latency
        noise_sigma=noise_sigma,
        device=device,
        u_min=torch.tensor([-MAX_LINEAR_VEL, -MAX_ANGULAR_VEL], device=device),
        u_max=torch.tensor([ MAX_LINEAR_VEL,  MAX_ANGULAR_VEL], device=device),
    )


def compute_command(
    controller: MPPI,
    current_pose_xyz: np.ndarray,
    current_yaw_rad: float,
    goal_xyz: np.ndarray,
    device: str = "cuda",
) -> tuple[float, float]:
    """
    Return (linear_vel m/s, angular_vel rad/s) for the current control step.
    """
    state = torch.tensor(
        [[current_pose_xyz[0], current_pose_xyz[1], current_yaw_rad]],
        dtype=torch.float32, device=device,
    )
    goal_xy = torch.tensor(goal_xyz[:2], dtype=torch.float32, device=device)
    controller.running_cost = lambda s, _: _running_cost(s, goal_xy)
    action = controller.command(state)
    return float(action[0, 0]), float(action[0, 1])
