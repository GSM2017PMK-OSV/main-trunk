"""N-альтернативный bandit: UCB + остановка по gap или бюджету."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BanditResult:
    n_arms: int
    n_pulls: int
    best_arm: int
    emp_means: np.ndarray
    ucb_scores: np.ndarray
    total_cost: float
    net_utility: float


class Bandit:
    def __init__(self, true_u: np.ndarray, sigma: float, tau: float,
                 budget: float, ucb_c: float = 1.0):
        self.true_u = np.asarray(true_u, dtype=float)
        self.sigma = float(sigma)
        self.tau = float(tau)
        self.budget = float(budget)
        self.ucb_c = float(ucb_c)
        self.n_arms = len(self.true_u)

    def _ucb(self, means: np.ndarray, counts: np.ndarray, t: int) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = np.where(
                counts > 0,
                self.ucb_c * self.sigma * np.sqrt(2 * np.log(t + 1) / counts),
                np.inf,
            )
        return means + bonus

    def run(self, rng: np.random.Generator | None = None,
            stop_gap: float = 0.01) -> BanditResult:
        rng = rng or np.random.default_rng(0)
        counts = np.zeros(self.n_arms)
        sums = np.zeros(self.n_arms)
        t = 0
        for i in range(self.n_arms):
            x = self.true_u[i] + self.sigma * rng.standard_normal()
            sums[i] += x
            counts[i] += 1
            t += 1
        max_pulls = max(self.n_arms, int(self.budget / self.tau))
        while t < max_pulls:
            means = sums / counts
            scores = self._ucb(means, counts, t)
            order = np.argsort(scores)[::-1]
            gap = scores[order[0]] - scores[order[1]] if self.n_arms > 1 else np.inf
            if gap < stop_gap and t > self.n_arms:
                break
            i = int(order[0])
            x = self.true_u[i] + self.sigma * rng.standard_normal()
            sums[i] += x
            counts[i] += 1
            t += 1
        means = sums / counts
        scores = self._ucb(means, counts, t)
        best = int(np.argmax(means))
        cost = self.tau * t
        return BanditResult(
            n_arms=self.n_arms, n_pulls=t, best_arm=best,
            emp_means=means, ucb_scores=scores,
            total_cost=cost, net_utility=float(self.true_u[best] - cost),
        )
