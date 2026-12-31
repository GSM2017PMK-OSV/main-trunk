"""Quality functional of the kiss."""

from __future__ import annotations

import numpy as np


def quality_functional(
    theta_dot: np.ndarray,
    phase_diff: np.ndarray,
    ds_dt: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    dt: float = 0.01,
) -> float:
    """Q = ∫ [α‖θ̇‖² + β‖ωA−ωB‖² + γ(ds/dt)²] dt (lower is better)."""
    integrand = (
        alpha * np.square(theta_dot)
        + beta * np.square(phase_diff)
        + gamma * np.square(ds_dt)
    )
    return float(np.sum(integrand) * dt)
