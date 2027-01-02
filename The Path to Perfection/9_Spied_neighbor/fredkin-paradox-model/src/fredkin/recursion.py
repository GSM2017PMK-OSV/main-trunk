"""Регресс Кляйна: иерархия вложенных задач остановки с бюджетом."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .stopping import OptimalStopping


@dataclass
class RecursionLevel:
    level: int
    tau: float
    budget: float
    value: float
    p_minus: float
    p_plus: float


class KleinRecursion:
    def __init__(self, u1: float, u2: float, sigma: float,
                 tau: float, budget: float, max_levels: int = 8):
        self.u1 = u1
        self.u2 = u2
        self.sigma = sigma
        self.tau = tau
        self.budget = budget
        self.max_levels = max_levels

    def solve(self) -> List[RecursionLevel]:
        levels: List[RecursionLevel] = []
        remaining = self.budget
        for k in range(self.max_levels):
            if remaining <= 0:
                break
            tau_k = self.tau * (1.5 ** k)
            stop = OptimalStopping(self.u1, self.u2, self.sigma, tau_k)
            res = stop.solve()
            value = res.value_continue_at_half - tau_k * res.value_continue_at_half
            levels.append(RecursionLevel(
                level=k,
                tau=tau_k,
                budget=remaining,
                value=value,
                p_minus=res.p_minus,
                p_plus=res.p_plus,
            ))
            remaining -= tau_k
        return levels


class BudgetRecursion:
    def __init__(self, budget: float, tau: float):
        if budget <= 0 or tau <= 0:
            raise ValueError("budget and tau must be > 0")
        self.budget = budget
        self.tau = tau

    def max_levels(self) -> int:
        return int(np.floor(self.budget / self.tau))

    def value_with_budget(self, u_best: float, u_alt: float) -> float:
        k = self.max_levels()
        return u_best - self.tau * k
