"""Термодинамика: энтропия, теплопроводность."""
from __future__ import annotations

import numpy as np


def entropy_production(p_tunnel: float, k_B: float = 1.380649e-23) -> float:
    """ΔS = -k_B ln P_тунн > 0."""
    return float(-k_B * np.log(max(p_tunnel, 1e-300)))


def heat_equation_step(
    T: np.ndarray, kappa: float, rho: float, cp: float, dx: float, dt: float
) -> np.ndarray:
    """Явный шаг: ρcp ∂T/∂t = κ ∂²T/∂x² + Q δ."""
    alpha = kappa / (rho * cp)
    cfl = alpha * dt / dx**2
    if cfl > 0.5:
        raise ValueError(f"Нестабильно: cfl={cfl:.2f}")
    return T + dt * alpha * (np.roll(T, -1) - 2 * T + np.roll(T, 1)) / dx**2


def energy_cost_information(bits: float, T: float, k_B: float = 1.380649e-23) -> float:
    """Принцип Ландауэра: E = k_B T ln 2 · ΔH."""
    return float(k_B * T * np.log(2) * bits)
