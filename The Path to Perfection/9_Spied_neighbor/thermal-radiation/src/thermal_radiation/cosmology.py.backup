"""Космологическое красное смещение теплового спектра (CMB)."""

from __future__ import annotations

import numpy as np

from .constants import k, h, c
from . import planck

# Температура CMB сегодня
T_CMB_TODAY = 2.7255  # К


def redshifted_temperature(T_emit, z):
    """T_obs = T_emit / (1 + z)."""
    return T_emit / (1.0 + z)


def cmb_spectrum_today(lam):
    """Спектр CMB сегодня (T = 2.7255 K)."""
    return planck.B_lambda(lam, T_CMB_TODAY)


def cmb_spectrum_at_redshift(lam_obs, z):
    """Спектр CMB, наблюдённый на красном смещении z.

    Наблюдаемая длина волны λ_obs = λ_emit · (1 + z),
    а температура T_obs = T_CMB / (1 + z).
    """
    T_obs = redshifted_temperature(T_CMB_TODAY, z)
    return planck.B_lambda(lam_obs, T_obs)


def peak_wavelength_cmb(z=0.0):
    """Пик CMB на красном смещении z, м."""
    T = redshifted_temperature(T_CMB_TODAY, z)
    return planck.peak_wavelength(T)


def cmb_peak_today_mm():
    """Пик CMB сегодня ≈ 1.06 мм (в согласии с наблюдениями)."""
    return peak_wavelength_cmb(0.0) * 1e3  # мм


def photon_energy_cmb_scale():
    """Характерная энергия фотона CMB: kT ≈ 2.35e-4 эВ."""
    T = T_CMB_TODAY
    eV = 1.602176634e-19
    return k * T / eV
