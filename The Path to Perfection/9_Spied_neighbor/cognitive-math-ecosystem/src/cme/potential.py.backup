"""Potential V(X; A, L) and its gradient. Single source of all equations."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    alpha: float = 1.0
    beta: float = 0.6
    gamma: float = 0.8
    delta: float = 0.5
    kappa: float = 1.2
    rho: float = 0.4
    lam: float = 0.3
    sigma: float = 0.9
    mu: float = 0.5
    eta: float = 0.7
    zeta: float = 1.0
    K: int = 4
    theta: float = 1.0


def lnK(p: Params) -> float:
    return float(np.log(p.K))


def phi(A: float, p: Params) -> float:
    return (p.alpha * p.delta + p.beta * p.gamma) / (p.gamma ** 2) * A


def psi(Ad: float, Ar: float, p: Params) -> float:
    target = (p.eta / p.mu) * Ad
    return max(0.0, target - (p.eta / p.mu) * Ar) if Ar > target else target


def H_target(A: float, p: Params) -> float:
    return lnK(p) * p.sigma / (p.sigma + p.lam * A * lnK(p))


def potential(X: np.ndarray, A: float, L: float, Ad: float, Ar: float,
              p: Params) -> float:
    F, U, V, H, S = X
    return (
        0.5 * p.alpha * (F - U) ** 2
        + 0.5 * p.beta * (F - phi(A, p)) ** 2
        + 0.5 * p.kappa * L * (1.0 - V) ** 2
        + 0.5 * p.lam * A * (lnK(p) - H) ** 2
        + 0.5 * p.mu * (S - psi(Ad, Ar, p)) ** 2
        + 0.5 * p.rho * A * V ** 2
        + 0.5 * p.sigma * (H - H_target(A, p)) ** 2
    )


def gradient(X: np.ndarray, A: float, L: float, Ad: float, Ar: float,
             p: Params) -> np.ndarray:
    F, U, V, H, S = X
    gF = p.alpha * (F - U) + p.beta * (F - phi(A, p))
    gU = -p.alpha * (F - U)
    gV = -p.kappa * L * (1.0 - V) + p.rho * A * V
    gH = -p.lam * A * (lnK(p) - H) + p.sigma * (H - H_target(A, p))
    gS = p.mu * (S - psi(Ad, Ar, p))
    return np.array([gF, gU, gV, gH, gS], dtype=float)
