"""
Target image → goal scene-graph node.

Pipeline:
  1. Encode the query target image with SigLIP.
  2. Compute cosine similarity against all node embeddings in the scene graph.
  3. Re-rank top-K candidates with LPIPS (aligns with the competition metric).
  4. Return the winning node's ID and 3D centroid as the navigation goal.

The open-classroom environment means the target is always one of the picture frames
on the floor — so we filter candidates by label == "picture frame" first.
"""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoProcessor, AutoModel


_siglip_model = None
_siglip_processor = None


def _get_siglip(device: str = "cuda"):
    global _siglip_model, _siglip_processor
    if _siglip_model is None:
        _siglip_model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(device).eval()
        _siglip_processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    return _siglip_model, _siglip_processor


def embed_image(image, device: str = "cuda") -> np.ndarray:
    """Return a normalised SigLIP embedding for a PIL Image or np.ndarray."""
    model, processor = _get_siglip(device)
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = model.get_image_features(**inputs)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()


def find_goal(
    graph,
    target_image,
    top_k: int = 5,
    device: str = "cuda",
) -> tuple[int, np.ndarray]:
    """
    Find the scene-graph node matching the target image.

    Args:
        graph:        networkx.Graph with SceneNode data on each node
        target_image: PIL Image or np.ndarray (the competition-provided target)
        top_k:        number of candidates to re-rank with LPIPS
        device:       torch device

    Returns:
        (node_id, centroid_world_xyz)
    """
    target_emb = embed_image(target_image, device)

    # Filter to picture-frame nodes only
    frame_nodes = [
        (nid, data["data"])
        for nid, data in graph.nodes(data=True)
        if data["data"].label == "picture frame"
    ]
    if not frame_nodes:
        raise RuntimeError("No 'picture frame' nodes in scene graph — check SAM 3 prompts")

    # Cosine similarity ranking
    scores = [
        (nid, node, float(np.dot(target_emb, node.siglip_embedding)))
        for nid, node in frame_nodes
    ]
    scores.sort(key=lambda x: x[2], reverse=True)
    candidates = scores[:top_k]

    # LPIPS re-rank (TODO: load candidate keyframe crops for LPIPS comparison)
    # For now return top cosine match
    best_nid, best_node, _ = candidates[0]
    return best_nid, best_node.centroid_world
