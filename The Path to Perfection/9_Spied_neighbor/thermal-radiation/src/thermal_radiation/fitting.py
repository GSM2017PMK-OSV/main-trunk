"""Подгонка параметров модели: T и масштаб (ε)."""

from __future__ import annotations

import numpy as np
from scipy import optimize

from . import planck
from .errors import ConvergenceError


def fit_temperature_and_scale(lam, flux, sigma=None,
                              T_bounds=(10.0, 1e7)):
    """Подгоняет T и масштаб ε: flux ≈ ε · B_λ(T).

    Полезно для серого тела или неизвестной калибровки.
    """
    lam = np.asarray(lam, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if sigma is None:
        sigma = np.ones_like(flux)
    else:
        sigma = np.asarray(sigma, dtype=float)

    def model(params):
        T, eps = params
        if T <= 0 or eps <= 0:
            return np.full_like(flux, np.inf)
        return eps * planck.B_lambda(lam, T)

    def residuals(params):
        return (flux - model(params)) / sigma

    # начальное приближение
    T0 = np.clip(
        (h_c_over_k_peak(lam, flux)),
        T_bounds[0] * 1.01, T_bounds[1] * 0.99,
    )
    eps0 = np.max(flux) / np.max(planck.B_lambda(lam, T0))

    result = optimize.least_squares(
        residuals,
        x0=[T0, eps0],
        bounds=([T_bounds[0], 1e-12], [T_bounds[1], np.inf]),
        method="trf",
        max_nfev=2000,
    )
    if not result.success:
        raise ConvergenceError(result.message)

    T_fit, eps_fit = result.x
    # ковариация из Jacobian
    try:
        J = result.jac
        cov = np.linalg.inv(J.T @ J)
        T_err = float(np.sqrt(cov[0, 0]))
        eps_err = float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        T_err = eps_err = np.nan

    return {
        "T_fit": float(T_fit),
        "T_err": T_err,
        "epsilon_fit": float(eps_fit),
        "epsilon_err": eps_err,
        "chi2": float(np.sum(result.fun ** 2)),
        "dof": int(len(lam) - 2),
        "success": bool(result.success),
    }


def h_c_over_k_peak(lam, flux):
    """Оценка T по пику спектра (закон Вина)."""
    from .constants import h, c, k
    lam_peak = lam[np.argmax(flux)]
    return h * c / (4.965 * k * lam_peak)
