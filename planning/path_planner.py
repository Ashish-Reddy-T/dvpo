"""
Topological A* path planner over the scene graph.

In the open-classroom environment path planning is straightforward:
  - Start node = current rover pose's nearest graph node
  - Goal  node = picture-frame node identified by target_matcher
  - Obstacle nodes (table, chair) are given high traversal cost

The scene graph edges already carry Euclidean-distance weights,
so networkx.astar_path gives the optimal topological route.
"""
from __future__ import annotations

import numpy as np
import networkx as nx


OBSTACLE_LABELS = {"table", "chair"}
OBSTACLE_COST_MULTIPLIER = 1e6    # effectively impassable


def _weighted_graph(graph: nx.Graph) -> nx.Graph:
    """Return a copy of the graph with obstacle edges penalised."""
    G = graph.copy()
    for nid, data in G.nodes(data=True):
        if data["data"].label in OBSTACLE_LABELS:
            for u, v in list(G.edges(nid)):
                G[u][v]["weight"] *= OBSTACLE_COST_MULTIPLIER
    return G


def nearest_node(graph: nx.Graph, position_xyz: np.ndarray) -> int:
    """Return the node ID whose centroid is closest to position_xyz."""
    best_id, best_dist = None, float("inf")
    for nid, data in graph.nodes(data=True):
        d = float(np.linalg.norm(data["data"].centroid_world - position_xyz))
        if d < best_dist:
            best_dist, best_id = d, nid
    return best_id


def plan(
    graph: nx.Graph,
    start_xyz: np.ndarray,
    goal_node_id: int,
) -> list[np.ndarray]:
    """
    Plan a path from start_xyz to goal_node_id.

    Returns ordered list of 3D waypoints (centroids) the rover should visit.
    """
    G = _weighted_graph(graph)
    start_node = nearest_node(G, start_xyz)

    def heuristic(u, v):
        a = G.nodes[u]["data"].centroid_world
        b = G.nodes[v]["data"].centroid_world
        return float(np.linalg.norm(a - b))

    node_path = nx.astar_path(G, start_node, goal_node_id, heuristic=heuristic, weight="weight")
    return [G.nodes[n]["data"].centroid_world for n in node_path]
