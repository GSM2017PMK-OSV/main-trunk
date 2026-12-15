"""Визуализация гиперграфа (2-рёбра как граф)."""
import matplotlib.pyplot as plt
import networkx as nx

from ruliad import Hypergraph


def draw(h: Hypergraph, title: str = "Hypergraph"):
    G = nx.Graph()
    G.add_nodes_from(h.vertices)
    for e in h.edges:
        verts = list(e)
        for i in range(len(verts) - 1):
            G.add_edge(verts[i], verts[i + 1])

    plt.figure(figsize=(8, 6))
    nx.draw(G, with_labels=True, node_color="lightblue",
            edge_color="gray", node_size=500)
    plt.title(title)
    plt.tight_layout()
    plt.savefig("hypergraph.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    h = Hypergraph.from_edges([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    draw(h, "Пример гиперграфа")
