"""Звёздные атмосферы: приближение Эддингтона и температура яркости."""

from __future__ import annotations

import numpy as np

from .constants import h, k, c, sigma
from . import planck, wien


def eddington_temperature_relation(L, R):
    """Эффективная температура звезды: T_eff = (L / (4πR²σ))^{1/4}.

    Parameters
    ----------
    L : float
        Светимость, Вт.
    R : float
        Радиус, м.
    """
    return (L / (4.0 * np.pi * R ** 2 * sigma)) ** 0.25


def luminosity_from_Teff(T_eff, R):
    """Обратная задача: L = 4πR² σ T_eff⁴."""
    return 4.0 * np.pi * R ** 2 * sigma * T_eff ** 4


def eddington_flux_profile(tau):
    """Приближение Эддингтона: B(τ) = (3F/4π)(τ + 2/3).

    τ — оптическая глубина (0 на поверхности).
    """
    return (3.0 / (4.0 * np.pi)) * (tau + 2.0 / 3.0)


def surface_flux_from_Teff(T_eff):
    """F_surface = σ T_eff⁴."""
    return sigma * T_eff ** 4


def limb_darkening_law(mu, u=0.6):
    """Закон потемнения к краю: I(μ)/I(1) = 1 − u(1 − μ).

    μ = cos θ (1 в центре диска, 0 на краю).
    """
    return 1.0 - u * (1.0 - np.asarray(mu))


def brightness_temperature(lam, flux):
    """Яркостная температура по определению B_λ(T_b) = flux.

    В пределе Вина: T_b ≈ hc / (λk · ln(2hc²/(λ⁵ flux))).
    """
    lam = np.asarray(lam, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if np.any(flux <= 0):
        raise ValueError("flux должен быть > 0")
    num = h * c
    den = lam * k * np.log(2.0 * h * c ** 2 / (lam ** 5 * flux))
    return num / den


def solar_effective_temperature():
    """T_eff Солнца из его светимости и радиуса (≈ 5772 K)."""
    L_sun = 3.828e26      # Вт
    R_sun = 6.957e8       # м
    return eddington_temperature_relation(L_sun, R_sun)


def compare_star_spectra(T_effs):
    """Возвращает словарь: T_eff → λ_max (м) для набора звёзд."""
    return {T: float(wien.wien_shift(T)) for T in T_effs}


def stellar_colors(T_eff):
    """RGB-цвет звезды по температуре (эмпирически, для визуализации)."""
    T = float(T_eff)
    if T < 3000:
        return (1.0, 0.5, 0.3)      # красный карлик
    if T < 5000:
        return (1.0, 0.85, 0.6)     # оранжевый
    if T < 6500:
        return (1.0, 0.98, 0.9)     # солнце
    if T < 10000:
        return (0.95, 0.97, 1.0)    # белая
    return (0.7, 0.8, 1.0)          # голубая
