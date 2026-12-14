"""Акустика: импульс давления «ебись»."""
from __future__ import annotations

import numpy as np


def pressure_impulse(
    rho_air: float, c_s: float, V0: float, r: float, t: float, t0: float, c_damp: float = 0.05
) -> float:
    """p'(r,t) ≈ ρ c V0 / (4πr) δ(t-t0-r/c), сглаженный."""
    delay = t - t0 - r / c_s
    if abs(delay) > 10 * c_damp:
        return 0.0
    env = np.exp(-(delay**2) / (2 * c_damp**2)) / (np.sqrt(2 * np.pi) * c_damp)
    return float(rho_air * c_s * V0 / (4 * np.pi * max(r, 1e-9)) * env)


def sound_pressure_level(p_rms: float, p_ref: float = 20e-6) -> float:
    """L_p = 20 log10(p_rms / p_ref)."""
    return float(20 * np.log10(max(p_rms, 1e-30) / p_ref))


def spectrum(V0: float, omega: np.ndarray, R: float, c_s: float) -> np.ndarray:
    """|p̃(ω)| ∝ V0 / (1 + (ωτ)²), τ = R/c_s."""
    tau = R / c_s
    return np.abs(V0 / (1 + (omega * tau) ** 2))


def arrival_time(r: float, c_s: float) -> float:
    return float(r / c_s)


def acoustic_duration(R: float, c_s: float) -> float:
    """τ_акуст = R / c_s."""
    return float(R / c_s)
