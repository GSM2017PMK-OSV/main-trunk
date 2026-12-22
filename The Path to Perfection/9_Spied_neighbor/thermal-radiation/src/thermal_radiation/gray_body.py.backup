"""Модель серого тела: ε(λ) — спектральная излучательная способность."""

from __future__ import annotations

import numpy as np

from . import planck


def B_lambda_gray(lam, T, epsilon=1.0):
    """Излучение серого тела: B_gray = ε · B_blackbody.

    Parameters
    ----------
    lam : array-like
        Длина волны, м.
    T : float or array-like
        Температура, К.
    epsilon : float or array-like
        Излучательная способность (0 ≤ ε ≤ 1). Может быть функцией λ.
    """
    eps = np.asarray(epsilon, dtype=float)
    if np.any((eps < 0) | (eps > 1)):
        raise ValueError("epsilon должно быть в диапазоне [0, 1]")
    return eps * planck.B_lambda(lam, T)


def energy_luminosity_gray(T, epsilon=1.0):
    """M_gray = ε σ T⁴ для серого тела с постоянной ε."""
    from .stefan_boltzmann import energy_luminosity
    return epsilon * energy_luminosity(T)


def emissivity_step(lam, lam0=5e-7):
    """Пример ступенчатой ε(λ): 1 при λ < λ0, иначе 0.5."""
    lam = np.asarray(lam, dtype=float)
    return np.where(lam < lam0, 1.0, 0.5)
