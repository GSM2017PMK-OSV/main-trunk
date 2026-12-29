"""Generalized model: accept k of n axioms."""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterable
import numpy as np


@dataclass
class GeneralResult:
    accepted: frozenset
    rejected: frozenset
    n_accept: int
    n_reject: int


class GeneralizedModel:
    """k of n: accept k, reject n-k."""

    def __init__(self, basis: tuple, k: int, order: tuple | None = None):
        if not (0 <= k <= len(basis)):
            raise ValueError(f"k={k} out of range for n={len(basis)}")
        self.basis = tuple(basis)
        self.k = k
        self.n = len(self.basis)
        self.n_reject = self.n - self.k
        self.order = tuple(order) if order else self.basis
        self._rank = {a: i for i, a in enumerate(self.order)}

    def n_interpretations(self) -> int:
        return comb(self.n, self.n_reject)

    def select(self, candidates: Iterable) -> GeneralResult:
        cands = sorted(set(candidates), key=lambda a: self._rank[a])
        if len(cands) < self.n_reject:
            raise ValueError(
                f"Need {self.n_reject} candidates, got {len(cands)}"
            )
        rejected = frozenset(cands[: self.n_reject])
        accepted = frozenset(self.basis) - rejected
        return GeneralResult(accepted, rejected, self.k, self.n_reject)

    def all_interpretations(self) -> list[GeneralResult]:
        return [
            GeneralResult(
                frozenset(self.basis) - frozenset(rej),
                frozenset(rej),
                self.k, self.n_reject,
            )
            for rej in combinations(self.basis, self.n_reject)
        ]

    def entropy(self) -> float:
        """Shannon entropy of the interpretation space (uniform)."""
        n = self.n_interpretations()
        return float(np.log2(n)) if n > 0 else 0.0

    def growth_table(self) -> list[dict]:
        """Compare n from 7 to 15 for fixed k."""
        rows = []
        for nn in range(7, 16):
            rows.append({
                "n": nn,
                "k": self.k,
                "reject": nn - self.k,
                "interpretations": comb(nn, nn - self.k),
                "log2": float(np.log2(comb(nn, nn - self.k))),
            })
        return rows
