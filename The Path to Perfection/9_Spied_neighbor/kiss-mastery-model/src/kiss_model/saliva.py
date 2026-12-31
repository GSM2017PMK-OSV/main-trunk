"""Saliva balance with breath-phase swallowing."""

from __future__ import annotations

import numpy as np

from .config import ModelConfig


def breathing_phase(t: float, breath_period: float = 4.0) -> float:
    """Phase in [0, 2π). Inspiration at φ = 0."""
    return 2.0 * np.pi * (t % breath_period) / breath_period


def saliva_rhs(t: float, s: np.ndarray, cfg: ModelConfig, breath_period: float = 4.0) -> np.ndarray:
    phi = breathing_phase(t, breath_period)
    # swallowing occurs near inspiration phase (φ ≈ 0)
    swallow = 0.5 * (1.0 + np.cos(phi))  # smooth bump, max at φ=0
    ds = cfg.q_production - cfg.q_exchange - swallow * max(s[0], 0.0)
    return np.array([ds])


def simulate_saliva(cfg: ModelConfig, s0: float = 0.1, breath_period: float = 4.0) -> dict:
    from scipy.integrate import solve_ivp

    t_eval = np.arange(0.0, cfg.t_end, cfg.dt)
    sol = solve_ivp(
        saliva_rhs,
        (0.0, cfg.t_end),
        [s0],
        args=(cfg, breath_period),
        t_eval=t_eval,
        method="RK45",
    )
    return {"t": sol.t, "s": sol.y[0]}
