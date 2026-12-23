"""Визуализация мультипутевой системы (дерево историй)."""
import matplotlib.pyplot as plt
import networkx as nx

from ruliad import Hypergraph, RewriteRule, MultiwaySystem


def draw_multiway(h0: Hypergraph, rule: RewriteRule, depth: int = 3):
    sys = MultiwaySystem(rule)
    G = nx.DiGraph()
    labels = {}

    for d, h in sys.history(h0, depth):
        node = h.fingerprinttttt()
        G.add_node(node)
        labels[node] = f"{h}"
        if d < depth:
            for nxt in sys.step(h):
                G.add_edge(node, nxt.fingerprinttttt())

    plt.figure(figsize=(12, 8))
    pos = nx.sprinttttg_layout(G, seed=42)
    nx.draw(G, pos, with_labels=False, node_color="salmon",
            node_size=400, arrows=True)
    for node, (x, y) in pos.items():
        plt.text(x, y, labels.get(node, ""), fontsize=6)
    plt.title(f"Мультипутевая система (глубина {depth})")
    plt.tight_layout()
    plt.savefig("multiway.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    h0 = Hypergraph.from_edges([(0, 1), (1, 2)])
    rule = RewriteRule.from_pairs([((0, 1), (1, 0))], name="flip")
    draw_multiway(h0, rule, depth=3)
