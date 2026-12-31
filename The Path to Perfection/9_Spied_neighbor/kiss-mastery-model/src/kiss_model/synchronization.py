"""Kuramoto synchronization between two partners."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .config import ModelConfig


def kuramoto_rhs(t: float, phi: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    phi_a, phi_b = phi
    dphi_a = cfg.omega_a + cfg.coupling_k * np.sin(phi_b - phi_a)
    dphi_b = cfg.omega_b + cfg.coupling_k * np.sin(phi_a - phi_b)
    return np.array([dphi_a, dphi_b])


def critical_coupling(cfg: ModelConfig) -> float:
    return abs(cfg.omega_a - cfg.omega_b) / 2.0


def simulate_kuramoto(cfg: ModelConfig) -> dict:
    t_eval = np.arange(0.0, cfg.t_end, cfg.dt)
    sol = solve_ivp(
        kuramoto_rhs,
        (0.0, cfg.t_end),
        [0.0, 0.5],
        args=(cfg,),
        t_eval=t_eval,
        method="RK45",
    )
    phase_diff = np.sin(sol.y[1] - sol.y[0])  # order-like indicator
    return {
        "t": sol.t,
        "phi_a": sol.y[0],
        "phi_b": sol.y[1],
        "phase_diff": sol.y[1] - sol.y[0],
        "order_indicator": phase_diff,
        "k_critical": critical_coupling(cfg),
    }
