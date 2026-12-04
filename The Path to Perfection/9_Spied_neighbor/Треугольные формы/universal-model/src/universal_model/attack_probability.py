"""
Вероятность BFT-атаки: хвост биномиального распределения.

Исправление: P_attack ≤ 1e-9 требует f ≥ Np + 6√(Np(1-p)),
а не f = 33 при N = 100, p = 0.4.
"""
from __future__ import annotations

import math
from typing import Iterable


def _binom_pmf(n: int, k: int, p: float) -> float:
    return math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))


def attack_probability(N: int, f: int, p: float = 0.4) -> float:
    """P_attack = Σ_{k=f+1}^{N} C(N,k) p^k (1-p)^{N-k}."""
    if not (0 <= f <= N):
        raise ValueError("Требуется 0 <= f <= N")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p должно быть в [0, 1]")
    return sum(_binom_pmf(N, k, p) for k in range(f + 1, N + 1))


def required_f(N: int, p: float = 0.4, target: float = 1e-9) -> int:
    """Минимальное f, при котором P_attack ≤ target."""
    for f in range(N + 1):
        if attack_probability(N, f, p) <= target:
            return f
    raise ValueError("target недостижим")


def required_f_gaussian(N: int, p: float = 0.4, sigma: float = 6.0) -> int:
    """Приближение: f ≥ Np + sigma·√(Np(1-p))."""
    return math.ceil(N * p + sigma * math.sqrt(N * p * (1 - p)))
