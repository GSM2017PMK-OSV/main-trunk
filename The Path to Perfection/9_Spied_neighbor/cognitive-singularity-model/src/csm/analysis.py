"""Аналитика: η, Λ, фазы."""

import numpy as np

from .integrator import Trajectory
from .model import P_ai
from .parameters import Params


def eta_series(traj: Trajectory) -> np.ndarray:
    return traj.eta


def lambda_of(t: float, p: Params) -> float:
    Pa = P_ai(t, p)
    return (p.kappa / p.mu) * (p.C_max + p.beta * Pa) / p.S_crit


def phase_curve(p: Params, t: np.ndarray) -> np.ndarray:
    return np.array([lambda_of(ti, p) for ti in t])
