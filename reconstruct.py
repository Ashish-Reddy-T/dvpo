"""
RECONSTRUCTION entrypoint (runs offline on the cloud GPU, between exploration and navigation).

Usage — target from the exploration log (recommended):
    python reconstruct.py --log logs/run.h5 --target-frame-idx 400

Usage — external target image:
    python reconstruct.py --log logs/run.h5 --target path/to/target.jpg

Outputs (written to --output-dir, default "output/"):
    scene_graph.pkl             open-vocabulary 3D scene graph (SceneNode list + NetworkX graph)
    goal_node.json              target node ID + 3D centroid {"goal_node_id": N, "goal_xyz": [x,y,z]}
    calibration/intrinsics.yaml fx, fy, cx, cy averaged from DA3 per-frame intrinsics
    slam_output/poses_raw.npy   (N,4,4) raw DPV-SLAM poses (unscaled)
    slam_output/poses_metric.npy (N,4,4) scale-aligned metric poses
    slam_output/rpm_per_frame.npy (N,) mean wheel RPM interpolated at frame timestamps
    slam_output/frame_ts.npy    (N,) Unix frame timestamps
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image


def _load_target(args, frames: np.ndarray) -> Image.Image:
    if args.target_frame_idx is not None:
        idx = args.target_frame_idx
        if idx < 0 or idx >= len(frames):
            raise ValueError(f"--target-frame-idx {idx} out of range [0, {len(frames)-1}]")
        print(f"    Using frame {idx} from exploration log as target image.")
        return Image.fromarray(frames[idx])
    if args.target is not None:
        return Image.open(args.target).convert("RGB")
    raise ValueError("Provide either --target or --target-frame-idx")


def main():
    parser = argparse.ArgumentParser(description="Offline SLAM + scene-graph reconstruction pipeline")
    parser.add_argument("--log",              required=True,  help="Path to HDF5 exploration log (e.g. logs/run.h5)")
    parser.add_argument("--target",           default=None,   help="Path to target image (jpg/png). Mutually exclusive with --target-frame-idx.")
    parser.add_argument("--target-frame-idx", default=None,   type=int,
                        help="Extract target image from the log at this frame index (0-based). Default: 400.")
    parser.add_argument("--output-dir",       default="output", help="Directory for all outputs")
    parser.add_argument("--dpvo-ckpt",        default="REPOS/DPVO/dpvo.pth")
    parser.add_argument("--da3-ckpt",         default="depth-anything/DA3-Metric-Large")
    parser.add_argument("--sam3-ckpt",        default="REPOS/sam3/checkpoints/sam3_large.pt")
    parser.add_argument("--device",           default="cuda")
    parser.add_argument("--keyframe-stride",  default=10, type=int,
                        help="Process every Nth frame for DA3+SAM3 (1=all frames, 10=every 10th). "
                             "Full set fed to DPVO regardless.")
    args = parser.parse_args()

    # Default target-frame-idx to 400 if neither target nor index given
    if args.target is None and args.target_frame_idx is None:
        args.target_frame_idx = 400

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    slam_dir = out / "slam_output"
    slam_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ #
    # Step 1: Load HDF5 + select target image                             #
    # ------------------------------------------------------------------ #
    print("[0/6] Loading HDF5 exploration log …")
    from slam.hdf5_loader import load, mean_rpm_per_frame
    data = load(args.log)
    frames   = data["frames"]       # (N, H, W, 3) uint8
    frame_ts = data["frame_ts"]     # (N,) float64
    rpms     = data["rpms"]

    print(f"    {len(frames)} frames, shape {frames.shape[1:]}")
    target_img = _load_target(args, frames)
    target_img.save(str(out / "target.jpg"))
    print(f"    Target image saved to {out}/target.jpg")

    # Select keyframes for DA3 + SAM3 (every Nth frame)
    stride = args.keyframe_stride
    kf_indices = list(range(0, len(frames), stride))
    keyframes  = [frames[i] for i in kf_indices]
    kf_ts      = frame_ts[kf_indices]
    print(f"    {len(keyframes)} keyframes (stride={stride})")

    # ------------------------------------------------------------------ #
    # Step 1: DPV-SLAM (all frames)                                        #
    # ------------------------------------------------------------------ #
    print("[1/6] Running DPV-SLAM …")
    from calibration.intrinsics import load as load_intrinsics
    from slam.dpvo_runner import run_offline

    # Use saved intrinsics if available; DPVO will run with DA3 estimate afterward
    intr_path = "calibration/intrinsics.yaml"
    if Path(intr_path).exists():
        saved = load_intrinsics(intr_path)
        intrinsics_list = [saved["fx"], saved["fy"], saved["cx"], saved["cy"]]
        print(f"    Loaded intrinsics from {intr_path}: {saved}")
    else:
        H, W = frames.shape[1], frames.shape[2]
        fx = fy = float(max(H, W))          # rough pinhole estimate
        cx, cy = W / 2.0, H / 2.0
        intrinsics_list = [fx, fy, cx, cy]
        print(f"    No intrinsics.yaml — using rough estimate fx=fy={fx:.0f}")

    run_offline(args.log, intrinsics=intrinsics_list, output_dir=str(slam_dir))
    # run_offline writes: poses_raw.npy, rpm_per_frame.npy, frame_ts.npy

    # ------------------------------------------------------------------ #
    # Step 2: DA3-METRIC-LARGE depth + intrinsics                         #
    # ------------------------------------------------------------------ #
    print("[2/6] Running DA3-METRIC-LARGE depth estimation …")
    from mapping.depth_runner import load_model as load_da3, run_batch as run_da3
    da3_model = load_da3(args.da3_ckpt, args.device)
    predictions = run_da3(da3_model, keyframes, device=args.device)

    from calibration.intrinsics import extract_da3_intrinsics, save as save_intrinsics
    intr = extract_da3_intrinsics(predictions)
    save_intrinsics(intr)
    print(f"    Intrinsics (from DA3): fx={intr['fx']:.1f}  fy={intr['fy']:.1f}  "
          f"cx={intr['cx']:.1f}  cy={intr['cy']:.1f}")

    # Depth arrays: list[ndarray (H,W)] for each keyframe
    depths      = [p.depth  for p in predictions]   # metric depth (m)
    confs       = [p.conf   for p in predictions]   # confidence [0..1]

    # ------------------------------------------------------------------ #
    # Step 3: Scale-align SLAM trajectory via wheel RPM                   #
    # ------------------------------------------------------------------ #
    print("[3/6] Aligning SLAM scale to wheel-RPM odometry …")
    from slam.scale_align import rpm_to_meters, fit_scale, apply_scale

    poses_raw     = np.load(str(slam_dir / "poses_raw.npy"))       # (N, 4, 4)
    rpm_per_frame = np.load(str(slam_dir / "rpm_per_frame.npy"))   # (N,)

    # dt per frame from actual timestamps
    dt_arr = np.diff(frame_ts)
    dt = float(np.median(dt_arr))
    odo = rpm_to_meters(rpm_per_frame, dt)
    scale = fit_scale(poses_raw, odo)
    print(f"    Scale factor: {scale:.4f}  (dt={dt*1000:.1f} ms/frame)")

    poses_metric = apply_scale(poses_raw, scale)
    np.save(str(slam_dir / "poses_metric.npy"), poses_metric)

    # ------------------------------------------------------------------ #
    # Step 4: SAM 3 segmentation of keyframes                             #
    # ------------------------------------------------------------------ #
    print("[4/6] Segmenting keyframes with SAM 3 …")
    from mapping.segmentation_runner import load_model as load_sam3, segment_keyframe
    sam3_model, sam3_processor = load_sam3(args.sam3_ckpt, args.device)
    all_masks = []
    for i, kf in enumerate(keyframes):
        masks = segment_keyframe(sam3_model, sam3_processor, kf)
        all_masks.append(masks)
        if (i + 1) % 20 == 0:
            print(f"    Segmented {i+1}/{len(keyframes)} keyframes …")

    # ------------------------------------------------------------------ #
    # Step 5: Build 3D scene graph                                         #
    # ------------------------------------------------------------------ #
    print("[5/6] Building 3D scene graph …")
    from mapping.scene_graph import build_nodes, build_graph, save as save_graph

    # Align keyframe poses: SLAM pose at keyframe index
    # poses_metric has one pose per *video* frame; subsample to keyframe indices
    kf_poses = poses_metric[kf_indices] if len(poses_metric) > len(kf_indices) else poses_metric

    nodes = build_nodes(
        keyframes=keyframes,
        depths=depths,
        confs=confs,
        masks_per_frame=all_masks,
        poses=kf_poses,
        intrinsics=intr,
        frame_indices=kf_indices,
    )
    graph = build_graph(nodes)
    save_graph(graph, str(out / "scene_graph.pkl"))
    print(f"    Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    # ------------------------------------------------------------------ #
    # Step 6: Find goal node                                               #
    # ------------------------------------------------------------------ #
    print("[6/6] Finding goal node via SigLIP similarity …")
    from retrieval.target_matcher import find_goal

    goal_id, goal_xyz = find_goal(graph, target_img, device=args.device)
    result = {"goal_node_id": int(goal_id), "goal_xyz": goal_xyz.tolist()}
    goal_path = out / "goal_node.json"
    with open(str(goal_path), "w") as f:
        json.dump(result, f, indent=2)
    print(f"    Goal node {goal_id} at xyz={goal_xyz}")
    print(f"\nDone. Outputs written to {out}/")
    print(f"  scene_graph.pkl  goal_node.json  target.jpg  calibration/intrinsics.yaml")


if __name__ == "__main__":
    main()
