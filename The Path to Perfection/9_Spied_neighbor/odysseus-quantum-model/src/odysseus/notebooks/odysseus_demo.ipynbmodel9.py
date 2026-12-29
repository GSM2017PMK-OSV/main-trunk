"""'5 of 9' model: 9 axioms, accept 5, reject 4."""

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

from .basis9 import Axiom9, BASIS9, ODYSSEUS_ORDER9, rank9
from .model import OdysseusModel


@dataclass
class Model9Result:
    accepted: frozenset[Axiom9]
    rejected: frozenset[Axiom9]
    rank_signature: tuple[int, ...]
    class_label: str  # A, B, C, D
    physical_status: str


class OdysseusModel9:
    """5 of 9: accept 5, reject 4."""

    def __init__(self):
        self.basis = BASIS9
        self.order = ODYSSEUS_ORDER9
        self.n_accept = 5
        self.n_reject = 4

    def size(self) -> int:
        return len(self.basis)

    def n_interpretations(self) -> int:
        from math import comb
        return comb(len(self.basis), self.n_reject)

    def select(self, candidates: Iterable[Axiom9]) -> Model9Result:
        """Reject first 4 in Odysseus order from candidates."""
        cands = sorted(set(candidates), key=rank9)
        if len(cands) < self.n_reject:
            raise ValueError(
                f"Need at least {self.n_reject} candidates, got {len(cands)}"
            )
        rejected = frozenset(cands[: self.n_reject])
        accepted = frozenset(self.basis) - rejected
        return self._make_result(accepted, rejected)

    def all_interpretations(self) -> list[Model9Result]:
        """All C(9,4) = 126 interpretations."""
        out = []
        for rej in combinations(self.basis, self.n_reject):
            rej_set = frozenset(rej)
            acc_set = frozenset(self.basis) - rej_set
            out.append(self._make_result(acc_set, rej_set))
        return out

    def _make_result(self, accepted, rejected) -> Model9Result:
        empirical = {Axiom9.C, Axiom9.U, Axiom9.P}
        n_emp_rej = len(rejected & empirical)
        n_meta_rej = len(rejected) - n_emp_rej

        class_map = {
            (4, 0): ("A", "metaphysical-radical"),
            (3, 1): ("B", "moderate"),
            (2, 2): ("C", "radical"),
            (1, 3): ("D", "unphysical"),
            (0, 4): ("D", "unphysical"),
        }
        label, status = class_map.get(
            (n_meta_rej, n_emp_rej), ("?", "unknown")
        )
        return Model9Result(
            accepted=accepted,
            rejected=rejected,
            rank_signature=tuple(sorted(rank9(a) for a in rejected)),
            class_label=label,
            physical_status=status,
        )

    def class_distribution(self) -> dict[str, int]:
        from collections import Counter
        return Counter(r.class_label for r in self.all_interpretations())
