"""Закон Стефана—Больцмана: полная энергетическая светимость."""

from __future__ import annotations

import numpy as np

from .constants import sigma


def energy_luminosity(T):
    """M(T) = σ T⁴, Вт·м⁻²."""
    T = np.asarray(T, dtype=float)
    return sigma * T ** 4


def sigma_value():
    """Постоянная Стефана—Больцмана ≈ 5.670374419e-8 Вт·м⁻²·К⁻⁴."""
    return sigma
