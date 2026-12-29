"""'4 of 11' model: 11 axioms, accept 4, reject 7."""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from collections import Counter

from .basis11 import (
    Axiom11, BASIS11, EMPIRICAL_11, ODYSSEUS_ORDER11, rank11,
)


@dataclass
class Model11Result:
    accepted: frozenset[Axiom11]
    rejected: frozenset[Axiom11]
    class_label: str
    physical_status: str


_CLASS_MAP = {
    (7, 0): ("A", "metaphysical-radical"),
    (6, 1): ("B", "moderate"),
    (5, 2): ("C", "radical"),
    (4, 3): ("D", "very-radical"),
    (3, 4): ("E", "unphysical"),
}


class OdysseusModel11:
    """4 of 11: accept 4, reject 7."""

    def __init__(self):
        self.basis = BASIS11
        self.order = ODYSSEUS_ORDER11
        self.n_accept = 4
        self.n_reject = 7

    def size(self) -> int:
        return len(self.basis)

    def n_interpretations(self) -> int:
        return comb(len(self.basis), self.n_reject)

    def select(self, candidates) -> Model11Result:
        cands = sorted(set(candidates), key=rank11)
        if len(cands) < self.n_reject:
            raise ValueError(
                f"Need at least {self.n_reject} candidates, got {len(cands)}"
            )
        rejected = frozenset(cands[: self.n_reject])
        accepted = frozenset(self.basis) - rejected
        return self._make(accepted, rejected)

    def all_interpretations(self) -> list[Model11Result]:
        return [
            self._make(
                frozenset(self.basis) - frozenset(rej),
                frozenset(rej),
            )
            for rej in combinations(self.basis, self.n_reject)
        ]

    def _make(self, accepted, rejected) -> Model11Result:
        n_emp = len(rejected & EMPIRICAL_11)
        n_meta = len(rejected) - n_emp
        label, status = _CLASS_MAP.get((n_meta, n_emp), ("?", "unknown"))
        return Model11Result(accepted, rejected, label, status)

    def class_distribution(self) -> dict[str, int]:
        return Counter(r.class_label for r in self.all_interpretations())
