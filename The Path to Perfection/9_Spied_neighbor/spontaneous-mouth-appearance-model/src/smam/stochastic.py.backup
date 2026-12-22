"""СДУ Ито + Фоккер–Планк."""
from __future__ import annotations

import numpy as np


def sigma_fdt(gamma: float, k_B: float, T: float) -> float:
    """Флуктуационно-диссипационная теорема: σ = sqrt(2 γ k_B T)."""
    return float(np.sqrt(2.0 * gamma * k_B * T))


def integrate_ito(
    n_steps: int,
    dt: float,
    m: float,
    gamma: float,
    k_B: float,
    T: float,
    x0: float,
    v0: float,
    F_ext: float = 0.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """СДУ Ито: m dv = [F - γv]dt + σ dW, dx = v dt."""
    rng = np.random.default_rng(seed)
    sigma = sigma_fdt(gamma, k_B, T)
    x = np.empty(n_steps)
    v = np.empty(n_steps)
    x[0], v[0] = x0, v0
    sqrt_dt = np.sqrt(dt)
    for i in range(1, n_steps):
        dW = rng.standard_normal() * sqrt_dt
        v[i] = v[i - 1] + dt * (F_ext - gamma * v[i - 1]) / m + sigma * dW / m
        x[i] = x[i - 1] + dt * v[i - 1]
    return {"t": np.arange(n_steps) * dt, "x": x, "v": v}


def fokker_planck_step(
    p: np.ndarray, v: np.ndarray, F: float, m: float, gamma: float, k_B: float, T: float, dv: float, dt: float
) -> np.ndarray:
    """Явный шаг для ∂p/∂t + v·∂x p = ... — только по скорости (1D)."""
    drift = (F - gamma * v) / m
    diffusion = gamma * k_B * T / m**2
    dpdv = (np.roll(p, -1) - np.roll(p, 1)) / (2 * dv)
    d2pdv2 = (np.roll(p, -1) - 2 * p + np.roll(p, 1)) / dv**2
    return p + dt * (-np.gradient(drift * p, dv) + gamma / m * np.gradient(v * p, dv) + diffusion * d2pdv2)
