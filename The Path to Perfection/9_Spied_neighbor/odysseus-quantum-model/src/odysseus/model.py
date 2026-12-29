"""The Odysseus model: 6 of 7, ordered, automatic selection."""

from dataclasses import dataclass
from typing import Iterable
import numpy as np

from .basis import Axiom, BASIS
from .order import ODYSSEUS_ORDER, precedes, minimal_violation, rank
from .interpretations import (
    Interpretation, ALL_INTERPRETATIONS,
)


@dataclass
class ModelResult:
    interpretation: Interpretation
    rank: int
    is_automatic: bool
    is_minimal: bool
    forbidden: bool
    reason: str


class OdysseusModel:
    """Meta-model of the quantum interpretation space."""

    def __init__(self):
        self.basis = BASIS
        self.order = ODYSSEUS_ORDER
        self.interpretations = ALL_INTERPRETATIONS
        self._by_rejected = {i.rejected: i for i in self.interpretations}
        self._rank = {a: rank(a) for a in self.basis}

    # ---- structural facts ------------------------------------------------

    def size(self) -> int:
        return len(self.basis)

    def n_interpretations(self) -> int:
        return len(self.interpretations)

    def rejected_per_interpretation(self) -> int:
        return 1  # 6 of 7

    # ---- Odysseus rule ---------------------------------------------------

    def select(self, rejected_candidates: Iterable[Axiom]) -> ModelResult:
        """Apply Odysseus rule: reject the first candidate in order."""
        candidates = set(rejected_candidates)
        if not candidates:
            return self._result(self._by_rejected[Axiom.R], reason="default")

        chosen = minimal_violation(candidates)
        interp = self._by_rejected[chosen]

        return ModelResult(
            interpretation=interp,
            rank=self._rank[chosen],
            is_automatic=(chosen == Axiom.R),
            is_minimal=(len(candidates) == 1),
            forbidden=False,
            reason=f"first in Odysseus order: {chosen.value}",
        )

    def select_two(self, a: Axiom, b: Axiom) -> ModelResult:
        """Two rejections — forbidden by the no-return rule (M10)."""
        if a == b:
            raise ValueError("Two distinct axioms required")
        first, second = (a, b) if precedes(a, b) else (b, a)
        interp = self._by_rejected[first]
        return ModelResult(
            interpretation=interp,
            rank=self._rank[first],
            is_automatic=False,
            is_minimal=False,
            forbidden=True,
            reason=(
                f"two rejections ({first.value}, {second.value}) forbidden: "
                f"{first.value} ≺ {second.value}; return prohibited"
            ),
        )

    # ---- internal --------------------------------------------------------

    def _result(self, interp: Interpretation, reason: str) -> ModelResult:
        return ModelResult(
            interpretation=interp,
            rank=self._rank[interp.rejected],
            is_automatic=(interp.rejected == Axiom.R),
            is_minimal=True,
            forbidden=False,
            reason=reason,
        )

    # ---- predictions (Born rule stub) ------------------------------------

    def born_rule(
        self, rho: np.ndarray, projectors: list[np.ndarray]
    ) -> np.ndarray:
        """Born rule predictions — identical for all interpretations."""
        rho = np.asarray(rho, dtype=complex)
        probs = np.array(
            [np.trace(rho @ np.asarray(P, dtype=complex)).real
             for P in projectors],
            dtype=float,
        )
        return probs
