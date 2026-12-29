"""Visualizations: order graph, interpretation map, forbidden transitions."""

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyArrowPatch

from .basis import BASIS, AXIOM_DESCRIPTIONS
from .order import ODYSSEUS_ORDER, rank
from .interpretations import ALL_INTERPRETATIONS


def plot_odysseus_order(path: str = "odysseus_order.png") -> str:
    """Linear order R -> U with empirical status colors."""
    fig, ax = plt.subplots(figsize=(12, 3))
    colors = {
        "metaphysical": "#d62728",
        "testable": "#ff7f0e",
        "verified": "#2ca02c",
    }
    for i, axiom in enumerate(ODYSSEUS_ORDER):
        info = AXIOM_DESCRIPTIONS[axiom]
        ax.scatter(i, 0, s=800, color=colors[info.empirical_status], zorder=3)
        ax.annotate(
            axiom.value,
            (i, 0),
            ha="center", va="center",
            fontsize=14, fontweight="bold", color="white",
            zorder=4,
        )
        ax.annotate(
            info.name,
            (i, -0.3),
            ha="center", va="top", fontsize=9,
        )
        if i < len(ODYSSEUS_ORDER) - 1:
            ax.annotate(
                "",
                xy=(i + 0.9, 0), xytext=(i + 0.1, 0),
                arrowprops=dict(arrowstyle="->", lw=2, color="black"),
            )
    ax.set_xlim(-0.7, len(ODYSSEUS_ORDER) - 0.3)
    ax.set_ylim(-0.8, 0.8)
    ax.axis("off")
    ax.set_title("Odysseus order: R ≺ L ≺ F ≺ M ≺ S ≺ C ≺ U", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_interpretation_map(path: str = "interpretation_map.png") -> str:
    """7 axioms ↔ 7 interpretations."""
    fig, ax = plt.subplots(figsize=(10, 7))
    G = nx.Graph()
    for axiom in BASIS:
        G.add_node(f"A::{axiom.value}", bipartite=0)
    for interp in ALL_INTERPRETATIONS:
        G.add_node(f"I::{interp.name}", bipartite=1)

    for axiom in BASIS:
        G.add_node(f"A::{axiom.value}", bipartite=0)
    for interp in ALL_INTERPRETATIONS:
        G.add_node(f"I::{interp.name}", bipartite=1)

    for axiom in BASIS:
        G.add_edge(f"A::{axiom.value}", f"A::{axiom.value}")
    for axiom in BASIS:
        for interp in ALL_INTERPRETATIONS:
            if interp.rejected == axiom:
                G.add_edge(f"A::{axiom.value}", f"I::{interp.name}")

    pos = nx.spring_layout(G, seed=42, k=0.9)
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[n for n in G.nodes if n.startswith("A::")],
        node_color="#1f77b4", node_size=900, label="Axiom",
    )
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=[n for n in G.nodes if n.startswith("I::")],
        node_color="#9467bd", node_size=900, label="Interpretation",
    )
    edges = [(u, v) for u, v in G.edges if u.startswith("A::") and v.startswith("I::")]
    nx.draw_networkx_edges(G, pos, edgelist=edges, width=2, edge_color="gray")
    labels = {n: n.split("::", 1)[1] for n in G.nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=9)
    ax.set_title("Bijection: axiom ↔ interpretation (rejected)")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_forbidden_transitions(path: str = "forbidden.png") -> str:
    """Illustrate M10: two rejections forbidden."""
    fig, ax = plt.subplots(figsize=(8, 3))
    labels = [a.value for a in ODYSSEUS_ORDER]
    xs = list(range(len(labels)))
    ax.plot(xs, [0] * len(xs), "o-", color="black", lw=2)
    for i, lbl in enumerate(labels):
        ax.annotate(lbl, (i, 0), ha="center", va="center",
                    color="white", fontweight="bold")
    # forbidden arc R -> U
    arc = FancyArrowPatch(
        (0, 0.3), (len(labels) - 1, 0.3),
        connectionstyle="arc3,rad=-0.3",
        arrowstyle="-|>", mutation_scale=20,
        color="red", lw=2, linestyle="--",
    )
    ax.add_patch(arc)
    ax.annotate(
        "запрещено (M10):\nR уже отвергнут → U нельзя отвергать",
        (2.5, 0.7), ha="center", color="red", fontsize=10,
    )
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(-0.5, 1.2)
    ax.axis("off")
    ax.set_title("No-return rule: two rejections forbidden")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_empirical_status(path: str = "empirical_status.png") -> str:
    """Bar chart of empirical status of axioms."""
    from collections import Counter
    counts = Counter(AXIOM_DESCRIPTIONS[a].empirical_status for a in BASIS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.keys(), counts.values(),
           color=["#2ca02c", "#d62728", "#ff7f0e"])
    ax.set_ylabel("Count")
    ax.set_title("Empirical status of axioms")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
