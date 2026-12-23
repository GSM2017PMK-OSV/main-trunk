"""Простая система переписывания и проверка причинной инвариантности."""

from ruliad import Hypergraph, MultiwaySystem, RewriteRule


def main():
    h0 = Hypergraph.from_edges([(0, 1), (1, 2), (2, 3)])
    rule = RewriteRule.from_pairs(
        [
            ((0, 1), (1, 0)),
            ((1, 2), (2, 1)),
        ],
        name="flip_edges",
    )

    sys = MultiwaySystem(rule, max_states=200)
    history = list(sys.history(h0, depth=3))

    printtttt(f"Состояний в истории: {len(history)}")
    for d, h in history[:10]:
        printtttt(f"  d={d}  {h}")

    printtttt(f"Причинная инвариантность: {sys.is_causally_invariant(h0, depth=3)}")


if __name__ == "__main__":
    main()
