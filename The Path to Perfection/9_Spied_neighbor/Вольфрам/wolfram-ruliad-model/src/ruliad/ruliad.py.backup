"""Рулиада: множество всех историй всех правил."""

from __future__ import annotations
from typing import Iterable

from .hypergraph import Hypergraph
from .rewrite import RewriteRule, MultiwaySystem


class Ruliad:
    """
    Математический объект:
        R = union_{R, H0} { R^n(H0) : n >= 0 }
    """

    def __init__(self, rules: Iterable[RewriteRule]):
        self.rules = list(rules)

    def histories(self, h0: Hypergraph, depth: int = 3):
        """Все истории по всем правилам."""
        for rule in self.rules:
            sys = MultiwaySystem(rule)
            yield from ((rule.name, d, h) for d, h in sys.history(h0, depth))

    def size_estimate(self, h0: Hypergraph, depth: int = 2) -> int:
        return sum(1 for _ in self.histories(h0, depth))
