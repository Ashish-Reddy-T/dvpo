"""
Open-vocabulary 3D scene graph builder.

Combines:
  - DPV-SLAM poses (metric-scaled via wheel RPM)
  - DA3-METRIC-LARGE depth + confidence maps
  - SAM 3 text-prompted masks

Each node in the graph represents a detected object instance with:
  - 3D centroid in world frame
  - semantic label (from SAM 3 text prompt)
  - SigLIP embedding (for target matching)
  - mean confidence (from DA3)

Output: networkx.Graph saved as scene_graph.pkl
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import networkx as nx
import numpy as np


@dataclass
class SceneNode:
    node_id: int
    label: str
    centroid_world: np.ndarray       # (3,) in meters
    siglip_embedding: np.ndarray     # (D,) normalized
    mean_confidence: float
    keyframe_ids: list[int] = field(default_factory=list)


def _backproject(mask: np.ndarray, depth: np.ndarray, conf: np.ndarray,
                 pose: np.ndarray, intrinsics: dict) -> np.ndarray | None:
    """
    Back-project masked depth pixels into world-frame 3D points.

    Returns (K, 3) array of world-frame points, or None if mask is empty.
    """
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]

    ys, xs = np.where(mask & (conf > 0.3))
    if len(ys) == 0:
        return None

    zs = depth[ys, xs].astype(np.float64)
    valid = zs > 0
    ys, xs, zs = ys[valid], xs[valid], zs[valid]
    if len(ys) == 0:
        return None

    # Camera-frame points
    xc = (xs - cx) * zs / fx
    yc = (ys - cy) * zs / fy
    pts_cam = np.stack([xc, yc, zs, np.ones_like(zs)], axis=1)  # (K, 4)

    # World-frame: pose is camera-to-world (4x4)
    pts_world = (pose @ pts_cam.T).T[:, :3]   # (K, 3)
    return pts_world


def _embed_crop(keyframe: np.ndarray, mask: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Embed the masked region of a keyframe with SigLIP."""
    import torch
    from transformers import AutoProcessor, AutoModel

    if not hasattr(_embed_crop, "_model"):
        _embed_crop._model = AutoModel.from_pretrained(
            "google/siglip-base-patch16-224").to(device).eval()
        _embed_crop._proc  = AutoProcessor.from_pretrained(
            "google/siglip-base-patch16-224")

    model, proc = _embed_crop._model, _embed_crop._proc

    # Crop bounding box
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros(768, dtype=np.float32)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    from PIL import Image
    crop = Image.fromarray(keyframe[y0:y1, x0:x1])

    inputs = proc(images=crop, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = model.get_image_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy().astype(np.float32)


def build_nodes(
    keyframes: list[np.ndarray],
    depths: list[np.ndarray],
    confs: list[np.ndarray],
    masks_per_frame: list[dict],
    poses: np.ndarray,
    intrinsics: dict,
    frame_indices: list[int],
    siglip_device: str = "cpu",
) -> list[SceneNode]:
    """
    Build SceneNode list from per-keyframe depth, masks, and SLAM poses.

    Args:
        keyframes:        list of (H,W,3) uint8 RGB arrays
        depths:           list of (H,W) float32 metric depth arrays
        confs:            list of (H,W) float32 confidence arrays [0..1]
        masks_per_frame:  list of dicts mapping prompt→list-of-(H,W)-bool-masks
        poses:            (K, 4, 4) camera-to-world poses for each keyframe
        intrinsics:       dict with fx, fy, cx, cy
        frame_indices:    original frame indices (for node.keyframe_ids)
        siglip_device:    device for SigLIP embedding ("cpu" or "cuda")

    Returns:
        list of SceneNode
    """
    nodes = []
    node_id = 0

    for ki, (kf, depth, conf, masks_dict) in enumerate(
        zip(keyframes, depths, confs, masks_per_frame)
    ):
        pose = poses[ki] if poses.ndim == 3 else poses  # (4,4)

        for label, mask_list in masks_dict.items():
            if not isinstance(mask_list, (list, tuple)):
                mask_list = [mask_list]
            for mask in mask_list:
                mask = np.asarray(mask, dtype=bool)
                if mask.sum() < 50:    # skip tiny masks
                    continue

                pts = _backproject(mask, depth, conf, pose, intrinsics)
                if pts is None or len(pts) == 0:
                    continue

                centroid = pts.mean(axis=0)
                mean_conf = float(conf[mask].mean())
                emb = _embed_crop(kf, mask, device=siglip_device)

                nodes.append(SceneNode(
                    node_id=node_id,
                    label=label,
                    centroid_world=centroid,
                    siglip_embedding=emb,
                    mean_confidence=mean_conf,
                    keyframe_ids=[frame_indices[ki]],
                ))
                node_id += 1

    return nodes


def build_graph(nodes: list[SceneNode]) -> nx.Graph:
    """
    Build a topological graph from scene nodes.
    Edge weight = Euclidean distance between centroids.
    """
    G = nx.Graph()
    for node in nodes:
        G.add_node(node.node_id, data=node)
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            dist = float(np.linalg.norm(a.centroid_world - b.centroid_world))
            G.add_edge(a.node_id, b.node_id, weight=dist)
    return G


def save(graph: nx.Graph, path: str = "scene_graph.pkl") -> None:
    with open(path, "wb") as f:
        pickle.dump(graph, f)


def load(path: str = "scene_graph.pkl") -> nx.Graph:
    with open(path, "rb") as f:
        return pickle.load(f)
