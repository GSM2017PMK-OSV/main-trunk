"""Leader-follower PD control for partner synchronization."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .config import ModelConfig


def pd_control(x_b: float, v_b: float, x_a: float, v_a: float, cfg: ModelConfig) -> float:
    return -cfg.kp * (x_b - x_a) - cfg.kd * (v_b - v_a)


def leader_follower_rhs(t: float, y: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    x_a, v_a, x_b, v_b = y
    # leader: harmonic reference
    d_x_a = v_a
    d_v_a = -cfg.omega0**2 * x_a
    # follower with PD control
    u = pd_control(x_b, v_b, x_a, v_a, cfg)
    d_x_b = v_b
    d_v_b = -cfg.omega0**2 * x_b + u
    return np.array([d_x_a, d_v_a, d_x_b, d_v_b])


def simulate_leader_follower(
    cfg: ModelConfig, x_a0: float = 0.1, x_b0: float = 0.0
) -> dict:
    t_eval = np.arange(0.0, cfg.t_end, cfg.dt)
    sol = solve_ivp(
        leader_follower_rhs,
        (0.0, cfg.t_end),
        [x_a0, 0.0, x_b0, 0.0],
        args=(cfg,),
        t_eval=t_eval,
        method="RK45",
    )
    return {
        "t": sol.t,
        "x_a": sol.y[0],
        "x_b": sol.y[2],
        "error": sol.y[2] - sol.y[0],
    }
