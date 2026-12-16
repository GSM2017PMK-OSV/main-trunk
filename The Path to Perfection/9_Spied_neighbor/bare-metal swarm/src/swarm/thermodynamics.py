"""Thermodynamics: energy per token, bare-metal jitter."""

from __future__ import annotations


def energy_per_token(
    gpu_power_w: float,
    tokens_per_sec: float,
) -> float:
    """Energy (Joules) per generated token."""
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    return gpu_power_w / tokens_per_sec


def jitter_ratio(
    jitter_bare_ns: float = 50.0,
    jitter_os_ns: float = 1_000_000.0,
) -> float:
    """Ratio of OS jitter to bare-metal jitter."""
    if jitter_bare_ns <= 0:
        raise ValueError("jitter_bare_ns must be positive")
    return jitter_os_ns / jitter_bare_ns


def heat_balance(
    p_total_w: float,
    h_area: float,
    t_ambient_c: float = 25.0,
) -> float:
    """Steady-state die temperature given power and cooling."""
    if h_area <= 0:
        raise ValueError("h_area must be positive")
    return t_ambient_c + p_total_w / h_area
