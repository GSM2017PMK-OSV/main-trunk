"""Байесовское восстановление температуры через MCMC (emcee).

Модель: flux_i = ε · B_λ(λ_i, T) + шум.
Параметры: T, ε (опционально фиксирован).
Априорные: T ∈ [T_min, T_max], ε ∈ [ε_min, ε_max].
"""

from __future__ import annotations

import numpy as np

from . import planck
from .errors import ConvergenceError

try:
    import emcee
    _HAS_EMCEE = True
except ImportError:  # pragma: no cover
    _HAS_EMCEE = False


def _require_emcee():
    if not _HAS_EMCEE:
        raise ImportError("Установите emcee: pip install emcee")


def log_prior(theta, T_bounds, eps_bounds):
    """Плоский априор в заданных границах."""
    T, eps = theta
    if not (T_bounds[0] < T < T_bounds[1]):
        return -np.inf
    if not (eps_bounds[0] < eps < eps_bounds[1]):
        return -np.inf
    return 0.0


def log_likelihood(theta, lam, flux, sigma, log_scale=True):
    """Логарифм правдоподобия (гауссов шум)."""
    T, eps = theta
    if T <= 0 or eps <= 0:
        return -np.inf
    model = eps * planck.B_lambda(lam, T)
    if log_scale:
        eps_floor = 1e-300
        r = (np.log(np.clip(flux, eps_floor, None))
             - np.log(np.clip(model, eps_floor, None))) / sigma
    else:
        r = (flux - model) / sigma
    return -0.5 * float(np.sum(r ** 2))


def log_posterior(theta, lam, flux, sigma, T_bounds, eps_bounds, log_scale):
    lp = log_prior(theta, T_bounds, eps_bounds)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, lam, flux, sigma, log_scale)


def fit_temperature_mcmc(
    lam,
    flux,
    sigma=None,
    T_bounds=(100.0, 1e5),
    eps_bounds=(0.01, 10.0),
    n_walkers=32,
    n_steps=2000,
    burn_in=500,
    seed=42,
    log_scale=True,
    progress=False,
):
    """Восстанавливает T (и ε) через MCMC.

    Returns
    -------
    dict с ключами:
        T_mean, T_std, T_median, T_ci68, T_ci95,
        eps_mean, eps_std,
        samples, acceptance_fraction, n_steps, n_walkers.
    """
    _require_emcee()

    lam = np.asarray(lam, dtype=float)
    flux = np.asarray(flux, dtype=float)
    if sigma is None:
        sigma = np.ones_like(flux)
    else:
        sigma = np.asarray(sigma, dtype=float)

    # начальные точки вокруг грубой оценки
    T0 = np.clip(
        np.median(T_bounds),
        T_bounds[0] * 1.01,
        T_bounds[1] * 0.99,
    )
    eps0 = np.clip(
        np.max(flux) / np.max(planck.B_lambda(lam, T0)),
        eps_bounds[0] * 1.01,
        eps_bounds[1] * 0.99,
    )

    rng = np.random.default_rng(seed)
    n_dim = 2
    initial = np.column_stack([
        T0 + rng.normal(0, 0.01 * T0, n_walkers),
        eps0 + rng.normal(0, 0.01 * eps0, n_walkers),
    ])
    initial[:, 0] = np.clip(initial[:, 0], T_bounds[0] * 1.01, T_bounds[1] * 0.99)
    initial[:, 1] = np.clip(initial[:, 1], eps_bounds[0] * 1.01, eps_bounds[1] * 0.99)

    sampler = emcee.EnsembleSampler(
        n_walkers, n_dim, log_posterior,
        args=(lam, flux, sigma, T_bounds, eps_bounds, log_scale),
    )
    sampler.run_mcmc(initial, n_steps, progress=progress)

    chain = sampler.get_chain(discard=burn_in, flat=True)
    T_samples = chain[:, 0]
    eps_samples = chain[:, 1]

    T_mean = float(np.mean(T_samples))
    T_std = float(np.std(T_samples))
    T_median = float(np.median(T_samples))
    T_ci68 = (float(np.percentile(T_samples, 16)),
              float(np.percentile(T_samples, 84)))
    T_ci95 = (float(np.percentile(T_samples, 2.5)),
              float(np.percentile(T_samples, 97.5)))

    return {
        "T_mean": T_mean,
        "T_std": T_std,
        "T_median": T_median,
        "T_ci68": T_ci68,
        "T_ci95": T_ci95,
        "eps_mean": float(np.mean(eps_samples)),
        "eps_std": float(np.std(eps_samples)),
        "samples": chain,
        "acceptance_fraction": float(np.mean(sampler.acceptance_fraction)),
        "n_steps": n_steps,
        "n_walkers": n_walkers,
    }


def convergence_diagnostics(samples, burn_in=0):
    """Диагностика сходимости: интегрированное время автокорреляции, R-hat.

    Parameters
    ----------
    samples : ndarray, shape (n_steps, n_walkers, n_dim)
        Цепочка до flatten.

    Returns
    -------
    dict с tau (по параметрам) и gelman_rubin (если walkers > 1).
    """
    chain = samples[burn_in:]
    n_steps, n_walkers, n_dim = chain.shape
    taus = []
    for d in range(n_dim):
        x = chain[:, :, d]
        # усредняем автокорреляцию по walkers
        acf = np.zeros(n_steps)
        for w in range(n_walkers):
            s = x[:, w]
            s = s - np.mean(s)
            var = np.var(s)
            if var == 0:
                continue
            for k in range(n_steps):
                if k == 0:
                    acf[k] += var
                else:
                    acf[k] += np.mean(s[:n_steps - k] * s[k:])
        acf /= n_walkers
        # интегрированное время: первое пересечение с 0
        tau = 1.0
        for k in range(1, n_steps):
            if acf[k] <= 0:
                break
            tau += 2.0 * acf[k] / acf[0]
        taus.append(float(tau))

    # Gelman-Rubin
    gelman = []
    for d in range(n_dim):
        means = np.mean(chain[:, :, d], axis=0)   # по walkers
        vars_ = np.var(chain[:, :, d], axis=0, ddof=1)
        W = np.mean(vars_)
        B = n_steps * np.var(means, ddof=1)
        if W > 0:
            var_hat = (n_steps - 1) / n_steps * W + B / n_steps
            gelman.append(float(np.sqrt(var_hat / W)))
        else:
            gelman.append(np.nan)

    return {"tau": taus, "gelman_rubin": gelman}
