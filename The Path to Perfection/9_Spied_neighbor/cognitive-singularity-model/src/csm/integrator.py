"""Численное интегрирование единой модели."""

from dataclasses import dataclass
import numpy as np
from .model import State, derivatives
from .parameters import Params, DEFAULT

@dataclass
class Trajectory:
    t: np.ndarray
    K: np.ndarray
    U: np.ndarray
    R: np.ndarray
    S: np.ndarray
    P_ai: np.ndarray

    @property
    def eta(self) -> np.ndarray:
        dK = np.gradient(self.K, self.t)
        dU = np.gradient(self.U, self.t)
        return np.where(dK > 1e-12, dU / dK, 0.0)

    @property
    def xi(self) -> np.ndarray:
        return self.S / (self.S + 1.0)

def simulate(
    p: Params = DEFAULT,
    state0: State = None,
    t_end: float = 200.0,
    dt: float = 0.05,
    method: str = "rk4",
) -> Trajectory:
    """Интегрировать систему. RK4 по умолчанию, стабилен при малом dt."""
    if state0 is None:
        state0 = State(K=1.0, U=0.0, R=1.0, S=0.0)

    n = int(t_end / dt) + 1
    t = np.linspace(0.0, t_end, n)
    X = np.zeros((n, 4))
    X[0] = state0.as_array()

    def f(x, ti):
        return derivatives(State.from_array(x), ti, p)

    for i in range(n - 1):
        ti = t[i]
        x = X[i]
        k1 = f(x, ti)
        k2 = f(x + 0.5 * dt * k1, ti + 0.5 * dt)
        k3 = f(x + 0.5 * dt * k2, ti + 0.5 * dt)
        k4 = f(x + dt * k3, ti + dt)
        X[i + 1] = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    from .model import P_ai
    Pa = np.array([P_ai(ti, p) for ti in t])

    return Trajectory(
        t=t, K=X[:, 0], U=X[:, 1], R=X[:, 2], S=X[:, 3], P_ai=Pa
    )
