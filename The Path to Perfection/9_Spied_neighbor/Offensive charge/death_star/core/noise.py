"""Шум, когерентность, вероятность успеха."""

import numpy as np


def depolarizing(rho: np.ndarray, q: float) -> np.ndarray:
    """Деполяризующий канал на кубит (упрощённо — на всё состояние)."""
    d = rho.shape[0]
    return (1 - q) * rho + q * np.eye(d) / d


def coherence(rho: np.ndarray) -> float:
    """l1-норма недиагональных элементов."""
    return float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))


def p_success(p0: float, n: int, g: int, q: float, gamma: float = 1.0) -> float:
    """p(q,g) = p0 * exp(-gamma*n*g*q)."""
    return p0 * np.exp(-gamma * n * g * q)


def p_total(p: float, T: int) -> float:
    """P(T) = 1 - (1-p)^T."""
    return 1 - (1 - p) ** T


def t_required(p: float, eta: float) -> int:
    """Минимальное T для надёжности eta."""
    if p <= 0:
        return 10**9
    return int(np.ceil(np.log(1 - eta) / np.log(1 - p)))


def g_max(c0: float, c_min: float, n: int, q: float) -> float:
    """Предел глубины по когерентности."""
    if q <= 0:
        return float("inf")
    return np.log(c0 / c_min) / (2 * n * q)
