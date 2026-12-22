"""Ядро: фаза на окружности, формула Эйлера, вращение."""

from __futrue__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class PhaseState:
    """Точка на единичной окружности: z = e^{iθ}."""
    theta: float

    @property
    def z(self) -> complex:
        return complex(np.cos(self.theta), np.sin(self.theta))

    def rotate(self, delta_theta: float) -> "PhaseState":
        return PhaseState(self.theta + delta_theta)

    def __repr__(self) -> str:
        return f"PhaseState(θ={self.theta:.4f}, z={self.z:.3f})"


@dataclass
class PhaseModel:
    """Линейный вырожденный случай: N=1, K=0, одна ω."""
    omega: float = 0.0
    history: list[float] = field(default_factory=list)

    def predict(self, state: PhaseState) -> PhaseState:
        return state.rotate(self.omega)

    def predict_batch(self, thetas: np.ndarray) -> np.ndarray:
        return thetas + self.omega

    def is_collapsed(self, eps: float = 1e-6) -> bool:
        return abs(self.omega) < eps

    def reset(self) -> None:
        self.omega = 0.0
        self.history.clear()

    def __repr__(self) -> str:
        state = "COLLAPSED" if self.is_collapsed() else "ACTIVE"
        return f"PhaseModel(ω={self.omega:.4f}, {state})"
