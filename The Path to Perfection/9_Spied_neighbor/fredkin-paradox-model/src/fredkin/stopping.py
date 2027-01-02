"""Дискретная оптимальная остановка с аналитическим байесовским обновлением."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import log_likelihood_ratio, bayes_update


@dataclass
class StoppingResult:
    p_minus: float
    p_plus: float
    value_stop_1: float
    value_continue_at_half: float
    tau: float
    sigma: float
    u1: float
    u2: float
    n_iter: int


class OptimalStopping:
    """
    V(p) = max{ p*u1 + (1-p)*u2,  -tau + E[V(p') | p] }.
    Сетка по p + квадратура по x (Гаусс-Эрмит).
    """

    def __init__(self, u1: float, u2: float, sigma: float, tau: float,
                 p_grid: int = 401, x_grid: int = 41, tol: float = 1e-10):
        if tau <= 0 or sigma <= 0:
            raise ValueError("tau and sigma must be > 0")
        self.u1, self.u2 = float(u1), float(u2)
        self.sigma, self.tau = float(sigma), float(tau)
        self.p_grid, self.x_grid, self.tol = p_grid, x_grid, tol

        z, w = np.polynomial.hermite_e.hermegauss(x_grid)
        self.z = z
        self.w = w / np.sqrt(2 * np.pi)
        self._p = np.linspace(0.0, 1.0, p_grid)

    def _g(self, p: np.ndarray) -> np.ndarray:
        return p * self.u1 + (1.0 - p) * self.u2

    def _continue_value(self, p: np.ndarray, V: np.ndarray) -> np.ndarray:
        x1 = self.u1 + self.sigma * self.z[None, :]
        x2 = self.u2 + self.sigma * self.z[None, :]
        llr1 = log_likelihood_ratio(x1, self.u1, self.u2, self.sigma)
        llr2 = log_likelihood_ratio(x2, self.u1, self.u2, self.sigma)
        p1 = bayes_update(p[:, None], llr1)
        p2 = bayes_update(p[:, None], llr2)
        V1 = np.interp(p1, self._p, V)
        V2 = np.interp(p2, self._p, V)
        exp_V = p[:, None] * (V1 @ self.w) + (1 - p[:, None]) * (V2 @ self.w)
        return -self.tau + exp_V.ravel()

    def solve(self, n_iter: int = 5000) -> StoppingResult:
        V = self._g(self._p).copy()
        it = 0
        for it in range(n_iter):
            cont = self._continue_value(self._p, V)
            V_new = np.maximum(self._g(self._p), cont)
            if np.max(np.abs(V_new - V)) < self.tol:
                V = V_new
                break
            V = V_new
        cont_mask = self._continue_value(self._p, V) > self._g(self._p) + 1e-9
        idx = np.where(cont_mask)[0]
        p_minus = float(self._p[idx[0]]) if len(idx) else 0.0
        p_plus = float(self._p[idx[-1]]) if len(idx) else 1.0
        return StoppingResult(
            p_minus=p_minus, p_plus=p_plus,
            value_stop_1=float(self._g(np.array([0.5]))[0]),
            value_continue_at_half=float(np.interp(0.5, self._p, V)),
            tau=self.tau, sigma=self.sigma, u1=self.u1, u2=self.u2,
            n_iter=it + 1,
        )

    def analytic_thresholds(self) -> tuple[float, float]:
        A = max(1.0, 1.0 / self.tau)
        return (1.0 / A) / (1.0 + 1.0 / A), A / (1.0 + A)
