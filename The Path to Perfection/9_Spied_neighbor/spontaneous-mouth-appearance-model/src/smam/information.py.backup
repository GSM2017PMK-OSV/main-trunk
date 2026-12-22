"""Информационная теория."""
from __future__ import annotations

import numpy as np


def shannon_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def mutual_information(joint: np.ndarray) -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y)."""
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    return float(shannon_entropy(px) + shannon_entropy(py) - shannon_entropy(joint.ravel()))


def kolmogorov_complexity_proxy(data: bytes) -> int:
    """Прокси: длина zlib-сжатия."""
    import zlib
    return len(zlib.compress(data))


def landauer_cost(bits: float, T: float, k_B: float = 1.380649e-23) -> float:
    return float(k_B * T * np.log(2) * bits)


def entropy_growth(omega_i: float, omega_f: float, k_B: float = 1.380649e-23) -> float:
    """ΔS = k_B ln(Ω_f / Ω_i)."""
    if omega_i <= 0 or omega_f <= 0:
        raise ValueError("Ω must be positive")
    return float(k_B * np.log(omega_f / omega_i))
