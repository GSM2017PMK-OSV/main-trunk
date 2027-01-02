"""Базовые примитивы: альтернативы, полезности, шумные наблюдения."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UtilityModel:
    """Две альтернативы с полезностями u1, u2."""
    u1: float
    u2: float

    @property
    def delta(self) -> float:
        """Истинная разница полезностей |u1 - u2|."""
        return abs(self.u1 - self.u2)

    @property
    def best(self) -> float:
        return max(self.u1, self.u2)


@dataclass(frozen=True)
class ObservationModel:
    """Шумная модель: X_i(t) = u_i + sigma * eps, eps ~ N(0,1)."""
    sigma: float = 1.0

    def sample(self, u: float, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return u + self.sigma * rng.standard_normal(n)


def expected_time_to_distinguish(delta: float, sigma: float) -> float:
    """Оценка E[T] ~ (sigma / delta)^2 (из статистики среднего)."""
    if delta <= 0:
        return float("inf")
    return (sigma / delta) ** 2
