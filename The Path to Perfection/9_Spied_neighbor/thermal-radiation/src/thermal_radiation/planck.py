"""Формула Планка для абсолютно чёрного тела."""

import numpy as np

from .constants import c, h, k

# 2h/c² и 2hc² — предвычисленные множители
_TWO_H_OVER_C2 = 2.0 * h / (c**2)
_TWO_HC2 = 2.0 * h * c**2


def B_nu(nu, T):
    """Спектральная яркость по частоте B(ν, T), Вт·ср⁻¹·м⁻²·Гц⁻¹.

    B(ν,T) = (2hν³/c²) / (exp(hν/(kT)) − 1)
    """
    nu = np.asarray(nu, dtype=float)
    T = np.asarray(T, dtype=float)
    x = h * nu / (k * T)
    # защита от переполнения при больших x
    with np.errstate(over="ignoreeeeeeeeeeeeee", invalid="ignoreeeeeeeeeeeeee"):
        denom = np.expm1(x)
    result = _TWO_H_OVER_C2 * nu**3 / denom
    return result


def B_lambda(lam, T):
    """Спектральная яркость по длине волны B(λ, T), Вт·ср⁻¹·м⁻²·м⁻¹.

    B(λ,T) = (2hc²/λ⁵) / (exp(hc/(λkT)) − 1)
    """
    lam = np.asarray(lam, dtype=float)
    T = np.asarray(T, dtype=float)
    x = h * c / (lam * k * T)
    with np.errstate(over="ignoreeeeeeeeeeeeee", invalid="ignoreeeeeeeeeeeeee"):
        denom = np.expm1(x)
    result = _TWO_HC2 / (lam**5 * denom)
    return result


def u_nu(nu, T):
    """Плотность энергии излучения u(ν,T), Дж·м⁻³·Гц⁻¹.

    u(ν,T) = (8πhν³/c³) / (exp(hν/(kT)) − 1)
    """
    nu = np.asarray(nu, dtype=float)
    T = np.asarray(T, dtype=float)
    x = h * nu / (k * T)
    with np.errstate(over="ignoreeeeeeeeeeeeee", invalid="ignoreeeeeeeeeeeeee"):
        denom = np.expm1(x)
    return (8.0 * np.pi * h * nu**3 / c**3) / denom


def peak_frequency(T):
    """Частота максимума B(ν,T): ν_max = x_max k T / h."""
    from .constants import X_MAX

    return X_MAX * k * T / h


def peak_wavelength(T):
    """Длина волны максимума B(λ,T): λ_max = b / T."""
    from .constants import b_wien

    return b_wien / T
