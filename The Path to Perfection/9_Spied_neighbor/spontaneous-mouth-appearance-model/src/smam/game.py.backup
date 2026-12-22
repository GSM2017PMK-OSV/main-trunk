"""Репликаторная динамика и равновесие Нэша."""
from __future__ import annotations

import numpy as np


def replicator_step(x: np.ndarray, U: np.ndarray, dt: float) -> np.ndarray:
    """ẋ_i = x_i [(Ux)_i - xᵀUx]."""
    payoff = U @ x
    avg = float(x @ payoff)
    x_new = x + dt * x * (payoff - avg)
    return np.clip(x_new, 0.0, 1.0)


def simulate_replicator(
    U: np.ndarray, x0: np.ndarray, n_steps: int = 1000, dt: float = 0.01
) -> dict[str, np.ndarray]:
    x = x0.astype(float).copy()
    x /= x.sum()
    traj = np.empty((n_steps, len(x)))
    traj[0] = x
    for i in range(1, n_steps):
        x = replicator_step(x, U, dt)
        s = x.sum()
        x = x / s if s > 0 else x
        traj[i] = x
    return {"t": np.arange(n_steps) * dt, "x": traj}


def nash_equilibrium_2x2(U: np.ndarray) -> np.ndarray | None:
    """Аналитическое равновесие для 2x2 (смешанное)."""
    a, b = U[0, 0], U[0, 1]
    c, d = U[1, 0], U[1, 1]
    denom = (a - b - c + d)
    if abs(denom) < 1e-12:
        return None
    p = (d - b) / denom
    if 0 <= p <= 1:
        return np.array([p, 1 - p])
    return None


def convergence_time(traj: np.ndarray, tol: float = 1e-3) -> float:
    """Первое время стабилизации."""
    for i in range(1, len(traj)):
        if np.max(np.abs(traj[i] - traj[-1])) < tol:
            return float(i)
    return float("inf")
