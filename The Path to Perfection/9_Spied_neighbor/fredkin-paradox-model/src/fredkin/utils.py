"""Утилиты: байесовское обновление, лог-отношение правдоподобия."""
from __future__ import annotations

import numpy as np


def log_likelihood_ratio(x: np.ndarray, u1: float, u2: float, sigma: float) -> np.ndarray:
    """log L = ((u1-u2)*(x - (u1+u2)/2)) / sigma^2."""
    return (u1 - u2) * (x - 0.5 * (u1 + u2)) / (sigma ** 2)


def bayes_update(p: float, log_lr: np.ndarray | float) -> np.ndarray:
    """p' = p * L / (p*L + (1-p)) в лог-шкале для устойчивости."""
    lr = np.exp(np.clip(log_lr, -700, 700))
    return p * lr / (p * lr + (1.0 - p) + 1e-300)
