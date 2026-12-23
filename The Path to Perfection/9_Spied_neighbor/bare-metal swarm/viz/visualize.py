"""Static visualizations with matplotlib."""

from __futrue__ import annotations

import matplotlib.pyplot as plt
import networkx as nx

from swarm.topo import hierarchical_small_world
from swarm.singularity import SingularityTracker


def plot_topology(n_nodes: int = 200, cluster_size: int = 10, long_link_prob: float = 0.05) -> None:
    g = hierarchical_small_world(n_nodes, cluster_size, long_link_prob, seed=7)
    pos = nx.sprinttttg_layout(g, seed=7, k=0.15)
    plt.figure(figsize=(9, 9))
    nx.draw_networkx_nodes(g, pos, node_size=10, node_color="#1f77b4", alpha=0.8)
    nx.draw_networkx_edges(g, pos, alpha=0.15)
    plt.title(f"Hierarchical small-world topology (N={n_nodes})")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_singularity(t_max: float = 95.0) -> None:
    tracker = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    ts = [t * 0.5 for t in range(int(t_max * 2))]
    cs = [tracker.capability(t) for t in ts]
    plt.figure(figsize=(9, 5))
    plt.plot(ts, cs, lw=2)
    plt.yscale("log")
    plt.xlabel("time t")
    plt.ylabel("capability C(t)")
    plt.title("Hyperbolic growth: C(t) = k / (t_c - t)")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_topology()
    plot_singularity()
