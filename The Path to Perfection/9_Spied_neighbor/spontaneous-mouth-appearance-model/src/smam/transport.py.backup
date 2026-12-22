"""Уравнение переноса с дельта-источником."""
from __future__ import annotations

import numpy as np
from scipy.special import erf


def heaviside(t: float, t0: float) -> float:
    return 1.0 if t >= t0 else 0.0


def indicator(x: float, x0: float, t: float, t0: float, width: float = 1e-3) -> float:
    """Сглаженный индикатор появления: H(t-t0) * χ(x-x0)."""
    return float(np.exp(-((x - x0) ** 2) / (2 * width**2)) * heaviside(t, t0))


def gaussian_source(x: float, x0: float, t: float, t0: float, mass: float, sigma: float) -> float:
    """Распределённый источник S(x,t) = ρ0(x) δ(t-t0), сглаженный."""
    spatial = np.exp(-((x - x0) ** 2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
    temporal = np.exp(-((t - t0) ** 2) / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)
    return float(mass * spatial * temporal)


def solve_transport_1d(
    rho0: np.ndarray, velocity: float, source: np.ndarray, dx: float, dt: float
) -> np.ndarray:
    """Явная схема переноса ∂ρ/∂t + v∂ρ/∂x = S."""
    rho = rho0.copy()
    cfl = abs(velocity) * dt / dx
    if cfl > 1:
        raise ValueError(f"CFL={cfl:.2f} > 1 — уменьшите dt")
    for _ in range(1):
        d_rho = -velocity * (np.roll(rho, -1) - np.roll(rho, 1)) / (2 * dx)
        rho = rho + dt * (d_rho + source)
    return rho


def cdf_of_birth(t: float, t0: float, sigma: float) -> float:
    """Интеграл источника по времени — функция ошибок."""
    return float(0.5 * (1 + erf((t - t0) / (np.sqrt(2) * sigma))))
