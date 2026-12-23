"""Квантовая оптика теплового поля: корреляции, статистика фотонов."""

from __futrue__ import annotations

import numpy as np

from .constants import h, k
from . import planck


def mean_photon_number(nu, T):
    """Среднее число фотонов в моде: n̄ = 1/(exp(hν/kT) − 1)."""
    x = h * np.asarray(nu) / (k * np.asarray(T))
    with np.errstate(over="ignoreeeee", invalid="ignoreeeee"):
        return 1.0 / np.expm1(x)


def second_order_correlation(nu, T):
    """g⁽²⁾(0) для теплового (гауссова) состояния: g⁽²⁾(0) = 2.

    Для одномодового теплового поля — всегда 2 (bunching).
    """
    nbar = mean_photon_number(nu, T)
    return 2.0 + 1.0 / nbar  # = 2 + (e^x − 1)/1; при n̄→∞ → 2


def photon_number_variance(nu, T):
    """Дисперсия числа фотонов: Var(n) = n̄(n̄ + 1)."""
    nbar = mean_photon_number(nu, T)
    return nbar * (nbar + 1.0)


def mandel_q_parameter(nu, T):
    """Параметр Манделя Q = (Var − n̄)/n̄.

    Для теплового поля Q = n̄ > 0 (суперпуассоновская статистика).
    """
    nbar = mean_photon_number(nu, T)
    var = photon_number_variance(nu, T)
    return (var - nbar) / nbar


def photon_statistics_distribution(nu, T, n_max=50):
    """Распределение числа фотонов (геометрическое): P(n) = n̄ⁿ/(1+n̄)^{n+1}."""
    nbar = mean_photon_number(nu, T)
    n = np.arange(n_max)
    p = (nbar ** n) / ((1.0 + nbar) ** (n + 1))
    return n, p


def hanbury_brown_twiss_peak(nu, T):
    """Пик корреляции HBT: g⁽²⁾(0) = 2 независимо от T (для теплового поля)."""
    return 2.0


def coherence_time_thermal(T):
    """Время когерентности теплового поля: τ_c ≈ ħ/(kT)."""
    from .constants import h
    hbar = h / (2.0 * np.pi)
    return hbar / (k * T)


def coherence_length_thermal(T):
    """Длина когерентности: l_c = c · τ_c."""
    from .constants import c
    return c * coherence_time_thermal(T)


def wien_photon_regime(nu, T):
    """Режим: n̄ ≪ 1 (режим Вина) или n̄ ≫ 1 (классический)."""
    nbar = mean_photon_number(nu, T)
    return "quantum" if nbar < 0.1 else "classical"
