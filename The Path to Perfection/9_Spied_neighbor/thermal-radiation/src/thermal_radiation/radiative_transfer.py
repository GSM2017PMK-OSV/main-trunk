"""Monte Carlo перенос излучения в среде.

Модель:
- среда с коэффициентом поглощения κ(λ) и рассеяния σ(λ);
- фотоны испускаются с границы или из объёма;
- отслеживаются: поглощение, рассеяние, вылет.
"""

from __future__ import annotations

import numpy as np

from . import planck


def sample_free_path(kappa, sigma, rng):
    """Сэмплирует длину свободного пробега: ℓ = −ln(ξ) / (κ + σ)."""
    total = kappa + sigma
    if total <= 0:
        return np.inf
    xi = rng.random()
    return -np.log(max(xi, 1e-12)) / total


def sample_direction_isotropic(rng, n=1):
    """Изотропное направление (единичный вектор)."""
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    phi = rng.uniform(0, 2 * np.pi, size=n)
    return np.column_stack([
        sin_theta * np.cos(phi),
        sin_theta * np.sin(phi),
        cos_theta,
    ])


def sample_planck_wavelength(T, rng, n=1):
    """Сэмплирует длину волны из распределения Планка.

    Использует обратное преобразование для B_λ(λ,T).
    """
    # сетка λ для численного построения CDF
    lam_grid = np.logspace(-8, -4, 2000)
    B = planck.B_lambda(lam_grid, T)
    cdf = np.cumsum(B)
    cdf /= cdf[-1]
    xi = rng.random(n)
    idx = np.searchsorted(cdf, xi)
    idx = np.clip(idx, 0, len(lam_grid) - 1)
    return lam_grid[idx]


def run_mc_transfer(
    T_source=5778.0,
    n_photons=1000,
    n_steps=200,
    kappa=1.0,
    sigma=0.5,
    box_size=1.0,
    seed=42,
):
    """Запускает Monte Carlo перенос излучения в кубе [0, box_size]³.

    Returns
    -------
    dict с распределением длин волн вылетевших фотонов,
    статистикой поглощения/рассеяния/вылета.
    """
    rng = np.random.default_rng(seed)
    lam = sample_planck_wavelength(T_source, rng, n=n_photons)

    positions = rng.uniform(0.0, box_size, size=(n_photons, 3))
    directions = sample_direction_isotropic(rng, n=n_photons)

    absorbed = np.zeros(n_photons, dtype=bool)
    escaped = np.zeros(n_photons, dtype=bool)
    scattered_count = np.zeros(n_photons, dtype=int)

    for step in range(n_steps):
        active = (~absorbed) & (~escaped)
        if not np.any(active):
            break
        n_active = int(np.sum(active))
        free = np.array([
            sample_free_path(kappa, sigma, rng) for _ in range(n_active)
        ])
        positions[active] += directions[active] * free[:, None]

        # проверка вылета
        out = np.any(
            (positions[active] < 0) | (positions[active] > box_size),
            axis=1,
        )
        active_indices = np.where(active)[0]
        escaped[active_indices[out]] = True

        # для оставшихся: поглощение или рассеяние
        remaining_idx = active_indices[~out]
        if len(remaining_idx) > 0:
            rand = rng.random(len(remaining_idx))
            prob_abs = kappa / (kappa + sigma)
            abs_mask = rand < prob_abs
            absorbed[remaining_idx[abs_mask]] = True
            scatter_idx = remaining_idx[~abs_mask]
            if len(scatter_idx) > 0:
                directions[scatter_idx] = sample_direction_isotropic(
                    rng, n=len(scatter_idx)
                )
                scattered_count[scatter_idx] += 1

    return {
        "wavelength": lam,
        "absorbed": absorbed,
        "escaped": escaped,
        "scattered_count": scattered_count,
        "n_photons": n_photons,
        "n_escaped": int(np.sum(escaped)),
        "n_absorbed": int(np.sum(absorbed)),
        "mean_scatterings": float(np.mean(scattered_count)),
    }


def escape_fraction(T_source=5778.0, n_photons=5000, kappa=1.0, sigma=0.5):
    """Доля вылетевших фотонов (эддингтоновское приближение)."""
    res = run_mc_transfer(
        T_source=T_source, n_photons=n_photons,
        kappa=kappa, sigma=sigma,
    )
    return res["n_escaped"] / res["n_photons"]


def build_emergent_spectrum(T_source=5778.0, n_photons=5000, n_bins=50):
    """Строит спектр вылетевших фотонов (гистограмма)."""
    res = run_mc_transfer(T_source=T_source, n_photons=n_photons)
    escaped_lam = res["wavelength"][res["escaped"]]
    if len(escaped_lam) == 0:
        return np.array([]), np.array([])
    hist, edges = np.histogram(escaped_lam, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist
