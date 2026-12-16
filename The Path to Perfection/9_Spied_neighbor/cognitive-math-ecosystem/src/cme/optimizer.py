"""Оптимизатор управления u = (A, L, Ad, Ar) для AGI-агента."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize
from .potential import Params, lnK
from .model import simulate, const_control
from .analysis import equilibrium, health_conditions


@dataclass
class OptimizerConfig:
    V_min: float = 0.6
    H_min: float | None = None
    S_min: float = 0.1
    D_max: float = 5.0
    w_V: float = 10.0
    w_H: float = 10.0
    w_S: float = 10.0
    w_A: float = 0.01
    w_L: float = 0.05
    horizon: float = 20.0
    dt: float = 0.05
    max_iter: int = 60


def _unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
    A = float(np.exp(theta[0]))
    L = float(1.0 / (1.0 + np.exp(-theta[1])))
    Ad = float(np.exp(theta[2]))
    Ar = float(np.exp(theta[3]))
    return A, L, Ad, Ar


def _pack(A: float, L: float, Ad: float, Ar: float) -> np.ndarray:
    eps = 1e-8
    return np.array([
        np.log(max(A, eps)),
        np.log(max(L, eps) / max(1.0 - L, eps)),
        np.log(max(Ad, eps)),
        np.log(max(Ar, eps)),
    ])


def _objective(theta: np.ndarray, x0: np.ndarray, p: Params,
               cfg: OptimizerConfig) -> float:
    A, L, Ad, Ar = _unpack(theta)
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    x_end = xs[-1]
    eq = equilibrium(A, L, Ad, Ar, p)
    target = np.array([eq["F"], eq["U"], eq["V"], eq["H"], eq["S"]])
    j = float(np.sum((x_end - target) ** 2))
    Hmin = cfg.H_min if cfg.H_min is not None else 0.5 * lnK(p)
    j += cfg.w_V * max(0.0, cfg.V_min - eq["V"]) ** 2
    j += cfg.w_H * max(0.0, Hmin - eq["H"]) ** 2
    j += cfg.w_S * max(0.0, cfg.S_min - eq["S"]) ** 2
    j += cfg.w_A * A ** 2 + cfg.w_L * (1.0 - L) ** 2
    diffs = np.diff(pots)
    if len(diffs):
        j += 100.0 * float(np.max(np.maximum(0.0, diffs)))
    return j


def solve(x0: np.ndarray, p: Params, cfg: OptimizerConfig | None = None,
          u0: tuple[float, float, float, float] | None = None
          ) -> dict:
    cfg = cfg or OptimizerConfig()
    u0 = u0 or (0.5, 1.0, 0.4, 0.1)
    theta0 = _pack(*u0)
    res = minimize(
        _objective, theta0,
        args=(x0, p, cfg),
        method="Nelder-Mead",
        options={"maxiter": cfg.max_iter, "xatol": 1e-3, "fatol": 1e-3},
    )
    A, L, Ad, Ar = _unpack(res.x)
    flags = health_conditions(A, L, Ad, Ar, p,
                              Vmin=cfg.V_min, Hmin=cfg.H_min, Smin=cfg.S_min)
    return {
        "A": A, "L": L, "Ad": Ad, "Ar": Ar,
        "J": float(res.fun),
        "converged": bool(res.success),
        "health": flags,
        "health_ok": all(flags.values()),
    }
