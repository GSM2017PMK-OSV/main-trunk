"""Likelihood для CMB: сравнение с COBE/FIRAS и Planck 2018.

Простая модель: T_CMB — единственный параметр.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from .constants import h, k, c
from . import planck
from .errors import DataNotFoundError, ConvergenceError

T_CMB_PLANCK_2018 = 2.7255  # К ± 0.0006


def planck_spectrum_cmb(nu_ghz, T):
    """B_ν(ν, T) для CMB. nu_ghz — частота в ГГц."""
    nu_hz = np.asarray(nu_ghz, dtype=float) * 1e9
    return planck.B_nu(nu_hz, T)


def chi2_temperature(T, nu_ghz, intensity, sigma):
    """χ² для CMB-спектра с параметром T."""
    if T <= 0:
        return np.inf
    model = planck_spectrum_cmb(nu_ghz, T)
    # модель в единицах данных (нормировка)
    scale = np.sum(model * intensity) / np.sum(model ** 2)
    resid = (intensity - scale * model) / sigma
    return float(np.sum(resid ** 2))


def fit_cmb_temperature(nu_ghz, intensity, sigma,
                        T_bounds=(2.70, 2.75)):
    """Восстанавливает T_CMB по данным COBE/FIRAS.

    Returns
    -------
    dict: T_fit, T_err, chi2, success.
    """
    result = optimize.minimize_scalar(
        lambda T: chi2_temperature(T, nu_ghz, intensity, sigma),
        bounds=T_bounds,
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success:
        raise ConvergenceError(result.message)

    T_fit = float(result.x)
    chi2_min = float(result.fun)
    dof = len(nu_ghz) - 1

    # ошибка через вторую производную
    eps = 1e-4
    chi2_p = chi2_temperature(T_fit + eps, nu_ghz, intensity, sigma)
    chi2_m = chi2_temperature(T_fit - eps, nu_ghz, intensity, sigma)
    d2 = (chi2_p - 2 * chi2_min + chi2_m) / eps ** 2
    T_err = float(np.sqrt(2.0 / d2)) if d2 > 0 else np.nan

    return {
        "T_fit": T_fit,
        "T_err": T_err,
        "chi2": chi2_min,
        "dof": dof,
        "chi2_per_dof": chi2_min / dof,
        "success": bool(result.success),
    }


def compare_with_planck2018(T_fit, T_err):
    """Сравнивает восстановленную T с Planck 2018."""
    diff = T_fit - T_CMB_PLANCK_2018
    sigma_diff = np.sqrt(T_err ** 2 + 0.0006 ** 2)
    z_score = diff / sigma_diff
    return {
        "T_fit": T_fit,
        "T_planck": T_CMB_PLANCK_2018,
        "diff": float(diff),
        "z_score": float(z_score),
        "compatible_2sigma": abs(z_score) < 2.0,
    }


def residual_spectrum(nu_ghz, intensity, T=2.7255):
    """Отклонение данных от модели Планка (в единицах σ)."""
    sigma = np.ones_like(intensity)  # заглушка; заменить на реальные ошибки
    model = planck_spectrum_cmb(nu_ghz, T)
    scale = np.sum(model * intensity) / np.sum(model ** 2)
    return (intensity - scale * model) / sigma


def load_cobe_firas_for_likelihood():
    """Загружает COBE/FIRAS (через download) и готовит данные."""
    from .download import load_cmb
    try:
        data = load_cmb()
    except DataNotFoundError as e:
        raise DataNotFoundError(
            f"{e}\nЗапустите: python scripts/fetch_data.py"
        ) from e
    return {
        "nu_ghz": data["frequency_ghz"],
        "intensity": data["intensity"],
        "sigma": data.get("uncertainty", np.ones_like(data["intensity"])),
    }


def run_full_analysis():
    """Полный пайплайн: загрузка → фит → сравнение с Planck 2018."""
    data = load_cobe_firas_for_likelihood()
    fit = fit_cmb_temperature(
        data["nu_ghz"], data["intensity"], data["sigma"],
    )
    comparison = compare_with_planck2018(fit["T_fit"], fit["T_err"])
    return {"fit": fit, "comparison": comparison}
