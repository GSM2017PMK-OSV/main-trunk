"""Релятивистская причинность."""
from __future__ import annotations

import numpy as np


def lorentz_gamma(V: float, c: float = 299792458.0) -> float:
    if V >= c:
        raise ValueError("V >= c")
    return float(1.0 / np.sqrt(1 - (V / c) ** 2))


def interval(dt: float, dx: float, c: float = 299792458.0) -> float:
    """ds² = c²dt² - dx²."""
    return float(c**2 * dt**2 - dx**2)


def causal(dt: float, dx: float, c: float = 299792458.0) -> bool:
    return interval(dt, dx, c) >= 0


def time_in_moving_frame(dt: float, dx: float, V: float, c: float = 299792458.0) -> float:
    gamma = lorentz_gamma(V, c)
    return float(gamma * (dt - V * dx / c**2))


def in_future_lightcone(dt: float, dx: float, c: float = 299792458.0) -> bool:
    return dt > 0 and causal(dt, dx, c)
