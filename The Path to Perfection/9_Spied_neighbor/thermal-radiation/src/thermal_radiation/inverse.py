"""Обратная задача: восстановление температуры по спектру.

Дано: наблюдённый спектр B_obs(λ_i) (с шумом).
Найти: T, минимизируя χ² = Σ (B_obs − B_model(T))² / σ².
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from .constants import h, c, k
from . import planck
from .errors import InvalidTemperatureError, ConvergenceError


def _chi2(T, lam, flux, sigma, log_scale=True):
    """χ² между данными и моделью Планка."""
    if T <= 0:
        return np.inf
    model = planck.B_lambda(lam, T)
    if log_scale:
        # работаем в логарифмах — устойчивее для широких диапазонов
        eps = 1e-300
        resid = (np.log(np.clip(flux, eps, None))
                 - np.log(np.clip(model, eps, None))) / np.clip(sigma, eps, None)
    else:
        resid = (flux - model) / sigma
    return float(np.sum(resid ** 2))


def fit_temperature(lam, flux, sigma=None, T_bounds=(10.0, 1e7),
                    log_scale=True):
    """Восстанавливает T по спектру.

    Parameters
    ----------
    lam : array-like
        Длины волн, м.
    flux : array-like
        Наблюдённые значения B(λ).
    sigma : array-like or None
        Ошибки измерений. Если None — равные веса.
    T_bounds : tuple
        Границы поиска T, К.
    log_scale : bool
        Минимизировать в логарифмах (рекомендуется).

    Returns
    -------
    dict с ключами: T_fit, T_err, chi2, success, n_points.
    """
    lam = np.asarray(lam, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if sigma is None:
        sigma = np.ones_like(flux)
    else:
        sigma = np.asarray(sigma, dtype=float)

    if np.any(lam <= 0):
        raise ValueError("Длины волн должны быть > 0")
    if np.any(flux <= 0):
        raise ValueError("Потоки должны быть > 0 (для лог-шкалы)")

    # начальное приближение по закону Вина
    lam_peak = lam[np.argmax(flux)]
    T0 = np.clip(c * h / (4.965 * k * lam_peak),
                 T_bounds[0] * 1.01, T_bounds[1] * 0.99)

    result = optimize.minimize_scalar(
        lambda T: _chi2(T, lam, flux, sigma, log_scale),
        bounds=T_bounds,
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 500},
    )

    if not result.success:
        raise ConvergenceError(f"Оптимизация не сошлась: {result.message}")

    T_fit = float(result.x)
    # оценка ошибки через второй производной (упрощённо)
    T_err = _estimate_error(T_fit, lam, flux, sigma, log_scale)

    return {
        "T_fit": T_fit,
        "T_err": T_err,
        "chi2": float(result.fun),
        "success": bool(result.success),
        "n_points": int(len(lam)),
    }


def _estimate_error(T, lam, flux, sigma, log_scale, eps=1e-3):
    """Оценка 1σ-ошибки через численную вторую производную χ²."""
    chi0 = _chi2(T, lam, flux, sigma, log_scale)
    chi_p = _chi2(T + eps, lam, flux, sigma, log_scale)
    chi_m = _chi2(T - eps, lam, flux, sigma, log_scale)
    d2 = (chi_p - 2 * chi0 + chi_m) / eps ** 2
    if d2 <= 0:
        return np.nan
    # для χ²-минимума σ_T ≈ sqrt(2 / d²χ²/dT²)
    return float(np.sqrt(2.0 / d2))


def temperature_from_color_ratio(lam1, lam2, flux1, flux2,
                                 T_bounds=(10.0, 1e7)):
    """Грубая оценка T по отношению потоков на двух длинах волн.

    В пределе Вина B(λ) ∝ λ⁻⁵ exp(−hc/(λkT)), поэтому
    ln(flux1/flux2) = −5 ln(λ1/λ2) − (hc/kT)(1/λ1 − 1/λ2).
    Отсюда T = (hc/k)(1/λ1 − 1/λ2) / [5 ln(λ2/λ1) + ln(flux2/flux1)].
    """
    lam1, lam2 = float(lam1), float(lam2)
    flux1, flux2 = float(flux1), float(flux2)
    if lam1 == lam2:
        raise ValueError("λ1 и λ2 должны различаться")
    if flux1 <= 0 or flux2 <= 0:
        raise ValueError("Потоки должны быть > 0")

    num = (h * c / k) * (1.0 / lam1 - 1.0 / lam2)
    den = 5.0 * np.log(lam2 / lam1) + np.log(flux2 / flux1)
    if den == 0:
        raise ValueError("Знаменатель равен нулю — вырожденный случай")
    T = num / den
    if T <= 0:
        raise InvalidTemperatureError(T)
    return float(np.clip(T, T_bounds[0], T_bounds[1]))


def add_synthetic_noise(lam, T, noise_level=0.01, seed=42):
    """Генерирует синтетический спектр с шумом (для тестов)."""
    rng = np.random.default_rng(seed)
    clean = planck.B_lambda(lam, T)
    noisy = clean * (1.0 + rng.normal(0.0, noise_level, size=clean.shape))
    noisy = np.clip(noisy, 1e-300, None)
    return noisy, clean
