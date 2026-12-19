"""Гравитационное красное смещение теплового спектра."""

from __future__ import annotations

import numpy as np

from .constants import h, k, c, sigma
from . import planck


def schwarzschild_radius(M):
    """Радиус Шварцшильда r_s = 2GM/c²."""
    G = 6.67430e-11
    return 2.0 * G * M / c ** 2


def gravitational_redshift(r, r_s):
    """z = 1/sqrt(1 − r_s/r) − 1 для наблюдателя на радиусе r > r_s."""
    r = np.asarray(r, dtype=float)
    if np.any(r <= r_s):
        raise ValueError("r должно быть > r_s")
    return 1.0 / np.sqrt(1.0 - r_s / r) - 1.0


def redshifted_T_local(T, r, r_s):
    """Наблюдаемая T = T_local / (1 + z)."""
    z = gravitational_redshift(r, r_s)
    return T / (1.0 + z)


def observed_spectrum(lam_obs, T_local, r, r_s):
    """Наблюдаемый спектр чёрного тела в гравитационном поле."""
    T_obs = redshifted_T_local(T_local, r, r_s)
    return planck.B_lambda(lam_obs, T_obs)


def hawking_temperature(M):
    """Температура Хокинга чёрной дыры: T_H = ħc³/(8πGMk)."""
    G = 6.67430e-11
    hbar = h / (2.0 * np.pi)
    return hbar * c ** 3 / (8.0 * np.pi * G * M * k)


def neutron_star_redshift(M_solar=1.4, R_km=10.0):
    """Красное смещение на поверхности нейтронной звезды."""
    M_sun = 1.98892e30
    M = M_solar * M_sun
    R = R_km * 1e3
    r_s = schwarzschild_radius(M)
    return float(gravitational_redshift(R, r_s))


def hawking_spectrum_peak(M):
    """Пиковая длина волны излучения Хокинга."""
    T_H = hawking_temperature(M)
    from . import wien
    return float(wien.wien_shift(T_H))
