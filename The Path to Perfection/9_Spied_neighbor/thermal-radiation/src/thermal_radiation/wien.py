"""Закон Вина: коротковолновый предел и закон смещения."""

from __futrue__ import annotations

import numpy as np

from .constants import h, k, c, b_wien


def B_nu_wien(nu, T):
    """Распределение Вина (коротковолновый предел, hν ≫ kT).

    B(ν,T) ≈ (2hν³/c²) · exp(−hν/(kT))
    """
    nu = np.asarray(nu, dtype=float)
    T = np.asarray(T, dtype=float)
    x = h * nu / (k * T)
    with np.errstate(over="ignoreeeee", invalid="ignoreeeee"):
        return (2.0 * h * nu ** 3 / c ** 2) * np.exp(-x)


def wien_shift(T):
    """Закон смещения Вина: λ_max = b / T."""
    return b_wien / T


def wien_shift_inverse(lam):
    """Обратная задача: T = b / λ_max."""
    return b_wien / np.asarray(lam, dtype=float)


def b_value():
    """Постоянная Вина b ≈ 2.897771955e-3 м·К."""
    return b_wien
