"""Hierarchical small-world topology."""

from __future__ import annotations

import math
import networkx as nx


def hierarchical_small_world(
    n_nodes: int,
    cluster_size: int = 16,
    long_link_prob: float = 0.01,
    seed: int = 0,
) -> nx.Graph:
    """Build a hierarchical small-world graph.

    Nodes grouped into clusters (ring inside), sparse long links between clusters.
    """
    if n_nodes <= 0:
        raise ValueError("n_nodes must be positive")
    if cluster_size <= 0:
        raise ValueError("cluster_size must be positive")

    rng = __import__("random").Random(seed)
    G = nx.Graph()
    n_clusters = math.ceil(n_nodes / cluster_size)

    # Inside-cluster ring
    for c in range(n_clusters):
        members = list(range(c * cluster_size, min((c + 1) * cluster_size, n_nodes)))
        for i, u in enumerate(members):
            v = members[(i + 1) % len(members)]
            if u != v:
                G.add_edge(u, v)

    # Long links between clusters
    for u in range(n_nodes):
        if rng.random() < long_link_prob:
            v = rng.randrange(n_nodes)
            if u != v:
                G.add_edge(u, v)

    return G


def diameter_estimate(n_nodes: int, avg_degree: float, long_link_prob: float) -> float:
    """Analytical estimate of average path length (hierarchical small world)."""
    if avg_degree <= 1:
        raise ValueError("avg_degree must be > 1")
    n_clusters = max(1, n_nodes // 16)
    k = max(2.0, avg_degree)
    return math.log(max(2, n_clusters)) / math.log(k) + 1.0 / max(long_link_prob * n_clusters, 1e-9)
