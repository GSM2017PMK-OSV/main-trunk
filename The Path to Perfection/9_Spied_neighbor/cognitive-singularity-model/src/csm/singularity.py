"""Фазовый переход: поиск критического времени и критической поверхности."""

import numpy as np
from scipy.optimize import brentq
from .parameters import Params
from .analysis import lambda_of
from .integrator import Trajectory, simulate

def find_critical_time(
    p: Params,
    t_max: float = 200.0,
    dt: float = 0.1,
) -> float | None:
    """Первое t, где Λ(t) пересекает 1 снизу вверх."""
    t = np.arange(0.0, t_max, dt)
    vals = np.array([lambda_of(ti, p) - 1.0 for ti in t])

    for i in range(len(t) - 1):
        if vals[i] <= 0.0 < vals[i + 1]:
            return float(brentq(lambda x: lambda_of(x, p) - 1.0, t[i], t[i + 1]))
    return None

def critical_surface(
    p: Params,
    kappa_grid: np.ndarray,
    mu_grid: np.ndarray,
) -> np.ndarray:
    """Λ на сетке (κ, μ) — показывает границу фаз."""
    KK, MM = np.meshgrid(kappa_grid, mu_grid, indexing="ij")
    Pa = p.P0
    return (KK / MM) * (p.C_max + p.beta * Pa) / p.S_crit

def eta_at_critical(traj: Trajectory, t_crit: float) -> float:
    idx = int(np.argmin(np.abs(traj.t - t_crit)))
    return float(traj.eta[idx])
