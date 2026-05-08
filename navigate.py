"""
NAVIGATION entrypoint (runs live during Stage 3).

Reads scene_graph.pkl and goal_node.json produced by reconstruct.py,
then drives the rover autonomously via Agora RTM.

Usage:
    python navigate.py --graph scene_graph.pkl --goal goal_node.json
"""
import argparse
import json
import time

import numpy as np

from mapping.scene_graph import load as load_graph
from planning.path_planner import plan, nearest_node
from control.mppi_controller import build_controller, compute_command
from slam.dpvo_runner import run_live
from telemetry.tracer import init as init_tracer, get as get_tracer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph",  default="scene_graph.pkl")
    parser.add_argument("--goal",   default="goal_node.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--otlp",   default="http://localhost:4317", help="OpenTelemetry endpoint")
    args = parser.parse_args()

    init_tracer(args.otlp)
    tracer = get_tracer()

    graph = load_graph(args.graph)
    with open(args.goal) as f:
        goal = json.load(f)
    goal_node_id = goal["goal_node_id"]
    goal_xyz = np.array(goal["goal_xyz"])

    intr = __import__("calibration.intrinsics", fromlist=["load"]).load()
    controller = build_controller(args.device)

    print(f"Navigating to node {goal_node_id} at {goal_xyz} …")

    for timestamp, pose in run_live(intrinsics=[intr["fx"], intr["fy"], intr["cx"], intr["cy"]]):
        with tracer.start_as_current_span("nav_step") as span:
            current_xyz = pose[:3, 3]
            yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))

            # Replan to current position
            waypoints = plan(graph, current_xyz, goal_node_id)
            if not waypoints:
                print("Reached goal!")
                break

            next_wp = waypoints[1] if len(waypoints) > 1 else waypoints[0]

            v, omega = compute_command(controller, current_xyz, yaw, next_wp, args.device)
            span.set_attribute("linear_vel", v)
            span.set_attribute("angular_vel", omega)

            # TODO: send (v, omega) via Agora RTM → /control endpoint
            print(f"  t={timestamp:.2f}  v={v:.3f}  ω={omega:.3f}  dist={np.linalg.norm(current_xyz - goal_xyz):.2f}m")

            dist_to_goal = np.linalg.norm(current_xyz - goal_xyz)
            if dist_to_goal < 0.15:    # within 15 cm of goal frame
                print("Goal reached!")
                break

        time.sleep(0.05)    # 20 Hz control loop


if __name__ == "__main__":
    main()
