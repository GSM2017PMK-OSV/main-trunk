"""
Непрерывное время: диффузия для log-отношения правдоподобия + free-boundary ODE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_bvp


@dataclass
class ContinuousResult:
    A: float
    tau: float
    mu: float
    V_at_0: float
    p_minus: float
    p_plus: float


class ContinuousStopping:
    def __init__(self, u1: float, u2: float, sigma: float, tau: float):
        if tau <= 0 or sigma <= 0:
            raise ValueError("tau and sigma must be > 0")
        self.u1, self.u2 = float(u1), float(u2)
        self.sigma, self.tau = float(sigma), float(tau)
        self.mu = (u1 - u2) ** 2 / (2 * sigma ** 2)

    def _solve_ode(self, A: float) -> float:
        gA = max(self.u1, self.u2)

        def ode(y, V):
            return np.vstack([V[1], 2 * (self.tau - self.mu * V[1])])

        def bc(Va, Vb):
            return np.array([Va[1], Vb[0] - gA])

        y = np.linspace(0, A, 100)
        V_init = np.vstack([np.full_like(y, gA), np.zeros_like(y)])
        sol = solve_bvp(ode, bc, y, V_init, tol=1e-6, max_nodes=2000)
        if not sol.success:
            return float("nan")
        return float(sol.sol(0.0)[0])

    def solve(self, A_min: float = 0.05, A_max: float = 5.0,
              n_scan: int = 60) -> ContinuousResult:
        As = np.linspace(A_min, A_max, n_scan)
        best = None
        for A in As:
            V0 = self._solve_ode(float(A))
            if np.isnan(V0):
                continue
            if best is None or V0 > best[1]:
                best = (float(A), V0)
        if best is None:
            raise RuntimeError("BVP did not converge for any A")
        A_best, V0_best = best
        p_plus = 1.0 / (1.0 + np.exp(-A_best))
        p_minus = 1.0 - p_plus
        return ContinuousResult(
            A=A_best, tau=self.tau, mu=self.mu,
            V_at_0=V0_best, p_minus=float(p_minus), p_plus=float(p_plus),
        )
