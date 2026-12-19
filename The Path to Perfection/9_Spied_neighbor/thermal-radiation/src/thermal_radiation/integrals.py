"""Интегральные характеристики излучения."""

from __future__ import annotations

import numpy as np
from scipy import integrate

from .constants import h, k, c, sigma
from . import planck


def total_energy_density(T):
    """u(T) = (4σ/c) T⁴ — полная плотность энергии, Дж·м⁻³."""
    return 4.0 * sigma * T ** 4 / c


def fraction_below_wavelength(lam_cut, T):
    """Доля энергии Планка с длиной волны < λ_cut.

    Использует замену переменной x = hc/(λkT),
    интегрируя по x от x_cut до ∞.

    Возвращает число в [0, 1].
    """
    x_cut = h * c / (lam_cut * k * T)

    def integrand(x):
        # Подынтегральное выражение пропорционально x³/(e^x − 1)
        if x == 0:
            return 0.0
        return x ** 3 / np.expm1(x)

    # Полный интеграл: π⁴/15
    total = np.pi ** 4 / 15.0
    partial, _ = integrate.quad(integrand, x_cut, np.inf, limit=200)
    return partial / total


def fraction_above_wavelength(lam_cut, T):
    """Доля энергии с λ > λ_cut."""
    return 1.0 - fraction_below_wavelength(lam_cut, T)


def fraction_in_band(lam_min, lam_max, T):
    """Доля энергии в диапазоне [λ_min, λ_max]."""
    return (fraction_below_wavelength(lam_max, T)
            - fraction_below_wavelength(lam_min, T))


def photon_number_density(T):
    """Плотность числа фотонов чёрного тела, м⁻³.

    n = (2ζ(3)/π²) · (kT/(ħc))³ · 8π  (с учётом поляризаций)
    Точнее: n = 16π ζ(3) (kT)³ / (h c)³.
    """
    zeta3 = 1.2020569031595942
    return 16.0 * np.pi * zeta3 * (k * T) ** 3 / (h * c) ** 3


def mean_photon_energy(T):
    """Средняя энергия фотона в тепловом спектре: u/n."""
    u = total_energy_density(T)
    n = photon_number_density(T)
    return u / n


def wien_peak_fraction(T):
    """Доля энергии в окрестности пика (демонстрационно)."""
    lam_max = planck.peak_wavelength(T)
    return fraction_in_band(0.5 * lam_max, 1.5 * lam_max, T)
