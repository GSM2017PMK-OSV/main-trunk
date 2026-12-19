"""Ядро единой модели."""

from dataclasses import dataclass
import numpy as np
from .parameters import Params

@dataclass
class State:
    K: float = 1.0
    U: float = 0.0
    R: float = 1.0
    S: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.K, self.U, self.R, self.S], dtype=float)

    @staticmethod
    def from_array(x: np.ndarray) -> "State":
        return State(*map(float, x))

def xi_of(S: float, S_star: float) -> float:
    return S / (S + S_star) if (S + S_star) > 0 else 0.0

def P_ai(t: float, p: Params) -> float:
    """Экспонента ИИ с затуханием: P0·exp(γ·t·exp(-t/τ))."""
    eff_gamma = p.gamma * np.exp(-t / p.gamma_tau)
    return p.P0 * np.exp(eff_gamma * t)

def derivatives(state: State, t: float, p: Params) -> np.ndarray:
    K, U, R, S = state.K, state.U, state.R, state.S
    Pa = P_ai(t, p)

    dK = p.alpha * K * K / (1.0 + K / p.K_sat) + Pa
    xi = xi_of(S, p.S_star)
    dU = p.C_max * xi * (R / (R + p.R0)) + p.beta * Pa
    dR = dK - dU - p.delta * R
    dS = p.kappa * dU - p.mu * S
    return np.array([dK, dU, dR, dS], dtype=float)

def regime(p: Params, Pa: float = None) -> str:
    """Определить режим по Λ."""
    if Pa is None:
        Pa = p.P0
    lam = (p.kappa / p.mu) * (p.C_max + p.beta * Pa) / p.S_crit
    if lam < 1.0:
        return "raw"        # первая модель
    if lam > 1.0:
        return "mature"     # вторая модель
    return "critical"
