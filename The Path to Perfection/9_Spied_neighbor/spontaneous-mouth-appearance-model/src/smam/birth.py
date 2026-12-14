"""Квантовое рождение: туннельная вероятность."""
from __future__ import annotations

import numpy as np


def tunneling_probability(
    mass: float, field: float, hbar: float = 1.054571817e-34
) -> float:
    """P ~ exp(-π m² / (ħ E))."""
    exponent = -np.pi * mass**2 / (hbar * field)
    return float(np.exp(max(exponent, -700.0)))  # защита от underflow


def birth_rate_poisson(lam: float, t: float) -> float:
    """Плотность вероятности времени ожидания T~Exp(λ)."""
    return float(lam * np.exp(-lam * t))


def spawn_volume_probability(vol_omega: float, vol_universe: float) -> float:
    """P(точка в Ω) ≈ Vol(Ω)/Vol(вселенной)."""
    return float(vol_omega / vol_universe)
