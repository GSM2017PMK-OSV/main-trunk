"""Болевая точка и функция поражения."""
import numpy as np
from math import gcd

def phi(r: int, a: int, N: int, peak_prob: float) -> float:
    """Φ(r) = Pr[пик] * 1[gcd(a^{r/2}±1,N) ∈ {p,q}]."""
    if r <= 0 or r % 2 != 0:
        return 0.0
    g1 = gcd(a ** (r // 2) - 1, N)
    g2 = gcd(a ** (r // 2) + 1, N)
    hit = int(1 < g1 < N or 1 < g2 < N)
    return peak_prob * hit

def find_target(a: int, N: int, r_max: int, peak_prob_fn) -> tuple[int, float]:
    """r̂ = argmax Φ(r)."""
    best_r, best_v = 0, -1.0
    for r in range(2, r_max + 1):
        v = phi(r, a, N, peak_prob_fn(r))
        if v > best_v:
            best_r, best_v = r, v
    return best_r, best_v
