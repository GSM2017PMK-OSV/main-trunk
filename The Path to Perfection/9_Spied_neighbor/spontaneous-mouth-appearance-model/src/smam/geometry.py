"""Level-set геометрия ротовой полости."""
from __future__ import annotations

import numpy as np


def phi(x: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Функция уровня: <0 внутри полости."""
    return np.linalg.norm(x - center, axis=-1) - radius


def euler_characteristic(genus: int) -> int:
    """χ(Ω) = 1 - g для области с родом g."""
    return 1 - genus


def evolve_level_set(
    phi0: np.ndarray, boundary_speed: np.ndarray, dt: float, grad_phi: np.ndarray
) -> np.ndarray:
    """Шаг эволюции ∂Φ/∂t + u·∇Φ = 0 (явная схема)."""
    return phi0 - dt * boundary_speed * grad_phi


def point_inside(phi_val: float) -> bool:
    """Механизм A: внутренний. Механизм B: граничный."""
    return phi_val < 0


def volume_estimate(phi_grid: np.ndarray, dx: float) -> float:
    """Объём области Φ<0 по сетке."""
    return float(np.sum(phi_grid < 0) * dx**3)
