"""Gradient flow: zeta * dX/dt = -grad V(X; A, L). RK4 integrator."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Callable
from .potential import Params, gradient, potential


@dataclass
class State:
    F: float
    U: float
    V: float
    H: float
    S: float
    t: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.F, self.U, self.V, self.H, self.S], dtype=float)

    @staticmethod
    def from_array(x: np.ndarray, t: float = 0.0) -> "State":
        return State(float(x[0]), float(x[1]), float(x[2]), float(x[3]),
                     float(x[4]), t)


Control = Callable[[float], tuple[float, float, float, float]]


def const_control(A: float, L: float, Ad: float | None = None,
                  Ar: float | None = None) -> Control:
    Ad = A if Ad is None else Ad
    Ar = 0.0 if Ar is None else Ar
    return lambda t: (A, L, Ad, Ar)


def _rhs(x: np.ndarray, t: float, ctrl: Control, p: Params) -> np.ndarray:
    A, L, Ad, Ar = ctrl(t)
    return -gradient(x, A, L, Ad, Ar, p) / p.zeta


def step(x: np.ndarray, t: float, dt: float, ctrl: Control, p: Params
         ) -> np.ndarray:
    k1 = _rhs(x, t, ctrl, p)
    k2 = _rhs(x + 0.5 * dt * k1, t + 0.5 * dt, ctrl, p)
    k3 = _rhs(x + 0.5 * dt * k2, t + 0.5 * dt, ctrl, p)
    k4 = _rhs(x + dt * k3, t + dt, ctrl, p)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(x0: np.ndarray, t_end: float, dt: float, ctrl: Control,
             p: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(np.ceil(t_end / dt)) + 1
    times = np.zeros(n)
    states = np.zeros((n, 5))
    pots = np.zeros(n)
    x = x0.astype(float).copy()
    t = 0.0
    for i in range(n):
        times[i] = t
        states[i] = x
        A, L, Ad, Ar = ctrl(t)
        pots[i] = potential(x, A, L, Ad, Ar, p)
        if i < n - 1:
            x = step(x, t, dt, ctrl, p)
            t += dt
    return times, states, pots
