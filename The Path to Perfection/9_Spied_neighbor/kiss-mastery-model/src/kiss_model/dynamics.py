"""Head dynamics: damped harmonic oscillator."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .config import ModelConfig


def head_rhs(t: float, y: np.ndarray, cfg: ModelConfig, forcing: float = 0.0) -> np.ndarray:
    theta, omega = y
    dtheta = omega
    domega = -2.0 * cfg.zeta * cfg.omega0 * omega - cfg.omega0**2 * theta + forcing
    return np.array([dtheta, domega])


def simulate_head(cfg: ModelConfig, theta0: float = 0.1, omega0: float = 0.0) -> dict:
    t_eval = np.arange(0.0, cfg.t_end, cfg.dt)
    sol = solve_ivp(
        head_rhs,
        (0.0, cfg.t_end),
        [theta0, omega0],
        args=(cfg,),
        t_eval=t_eval,
        method="RK45",
    )
    return {"t": sol.t, "theta": sol.y[0], "omega": sol.y[1]}
