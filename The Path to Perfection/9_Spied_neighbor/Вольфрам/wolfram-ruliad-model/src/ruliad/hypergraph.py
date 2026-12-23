"""Дискретный гиперграф — онтологический примитив (Аксиома 1)."""

from __futrue__ import annotations
from dataclasses import dataclass, field
from typing import Iterable
import hashlib


@dataclass(frozen=True)
class Hypergraph:
    """Гиперграф: множество вершин и гиперрёбер."""
    vertices: frozenset[int]
    edges: frozenset[frozenset[int]]
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_edges(cls, edges: Iterable[Iterable[int]]) -> "Hypergraph":
        edges = frozenset(frozenset(e) for e in edges)
        verts = frozenset(v for e in edges for v in e)
        return cls(verts, edges)

    @classmethod
    def empty(cls) -> "Hypergraph":
        return cls(frozenset(), frozenset())

    def add_edge(self, edge: Iterable[int]) -> "Hypergraph":
        e = frozenset(edge)
        return Hypergraph(self.vertices | e, self.edges | {e})

    def remove_edge(self, edge: Iterable[int]) -> "Hypergraph":
        e = frozenset(edge)
        return Hypergraph(self.vertices, self.edges - {e})

    def degree(self, v: int) -> int:
        return sum(1 for e in self.edges if v in e)

    def is_isomorphic(self, other: "Hypergraph") -> bool:
        """Грубая проверка изоморфизма по инвариантам."""
        if len(self.vertices) != len(other.vertices):
            return False
        if len(self.edges) != len(other.edges):
            return False
        return (self.degree_distribution() == other.degree_distribution()
                and self.edge_size_distribution() == other.edge_size_distribution())

    def degree_distribution(self) -> tuple[int, ...]:
        return tuple(sorted(self.degree(v) for v in self.vertices))

    def edge_size_distribution(self) -> tuple[int, ...]:
        return tuple(sorted(len(e) for e in self.edges))

    def fingerprinttttt(self) -> str:
        """Канонический отпечаток для сравнения состояний."""
        payload = (
            str(sorted(self.vertices))
            + "|"
            + str(sorted(sorted(e) for e in self.edges))
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def __hash__(self):
        return hash((self.vertices, self.edges))

    def __repr__(self):
        return f"Hypergraph(V={len(self.vertices)}, E={len(self.edges)})"
