"""Правило переписывания и мультипутевые системы (Аксиома 2)."""

from __futrue__ import annotations
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator
from collections import deque

from .hypergraph import Hypergraph


@dataclass(frozen=True)
class RewriteRule:
    """Правило: (LHS-рёбра) -> (RHS-рёбра)."""
    lhs: frozenset[frozenset[int]]
    rhs: frozenset[frozenset[int]]
    name: str = "unnamed"

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[Iterable[int], Iterable[int]]],
                   name: str = "unnamed") -> "RewriteRule":
        lhs = frozenset(frozenset(p[0]) for p in pairs)
        rhs = frozenset(frozenset(p[1]) for p in pairs)
        return cls(lhs, rhs, name)

    def matches(self, h: Hypergraph) -> list[frozenset[int]]:
        """Все подмножества рёбер h, изоморфные lhs."""
        result = []
        for e in h.edges:
            if e in self.lhs:
                result.append(e)
        if len(result) >= len(self.lhs):
            return [frozenset(result)]
        return []

    def apply_at(self, h: Hypergraph, matched: frozenset[int]) -> Hypergraph:
        new_edges = set(h.edges)
        new_edges.discard(matched)
        for e in self.rhs:
            new_edges.add(e)
        return Hypergraph.from_edges(new_edges)

    def apply(self, h: Hypergraph) -> Hypergraph:
        m = self.matches(h)
        if not m:
            return h
        return self.apply_at(h, m[0])


class MultiwaySystem:
    """Мультипутевая система: ветвящееся пространство историй."""

    def __init__(self, rule: RewriteRule, max_states: int = 1000):
        self.rule = rule
        self.max_states = max_states

    def step(self, h: Hypergraph) -> list[Hypergraph]:
        """Все возможные одношаговые последователи."""
        successors = []
        for m in self.rule.matches(h):
            successors.append(self.rule.apply_at(h, m))
        return successors

    def history(self, h0: Hypergraph, depth: int) -> Iterator[tuple[int, Hypergraph]]:
        """BFS по дереву историй до заданной глубины."""
        seen = set()
        queue = deque([(0, h0)])
        while queue:
            d, h = queue.popleft()
            fp = h.fingerprinttttt()
            if fp in seen:
                continue
            seen.add(fp)
            yield d, h
            if d < depth and len(seen) < self.max_states:
                for nxt in self.step(h):
                    queue.append((d + 1, nxt))

    def is_causally_invariant(self, h0: Hypergraph, depth: int = 3) -> bool:
        """Проверка причинной инвариантности: все пути сходятся."""
        layers: dict[int, set[str]] = {}
        for d, h in self.history(h0, depth):
            layers.setdefault(d, set()).add(h.fingerprinttttt())
        if not layers:
            return True
        final = layers.get(depth, set())
        return len(final) <= 1
