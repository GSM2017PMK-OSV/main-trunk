"""Численная реализация единой модели укуса тайпана"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .parameters import ModelParameters, default_parameters


@dataclass
class SimulationResult:
    t: np.ndarray
    C_T: np.ndarray
    C_E: np.ndarray
    C_H: np.ndarray
    V: np.ndarray
    A: np.ndarray
    theta_A: np.ndarray
    P: np.ndarray
    Th: np.ndarray
    F: np.ndarray
    M: np.ndarray
    L: np.ndarray
    params: ModelParameters


def _rhs(t, y, p: ModelParameters, antidote_active: bool):
    P, F = y
    # Концентрации яда
    decay_T = np.exp(-p.lambda_T * t)
    decay_E = np.exp(-p.lambda_E * t)
    C_T = p.alpha_T * p.dose_mg * decay_T
    C_E = p.alpha_E * p.dose_mg * decay_E

    # Математическое «противоядие»: ускоренное выведение
    if p.antidote_enabled and antidote_active:
        C_T *= np.exp(-p.antidote_clearance * (t - p.antidote_time_min))
        C_E *= np.exp(-p.antidote_clearance * (t - p.antidote_time_min))

    # Коагулопатия
    dP = -(p.k_cat * C_E * P) / (p.K_m + max(P, 1e-12))
    Th = max(p.P0 - P, 0.0)
    dF = -p.k_F * Th * F
    return [dP, dF]


def simulate(params: ModelParameters | None = None) -> SimulationResult:
    p = params or default_parameters()

    t_eval = np.arange(0.0, p.t_max + p.dt, p.dt)

    def rhs(t, y):
        active = p.antidote_enabled and t >= p.antidote_time_min
        return _rhs(t, y, p, active)

    sol = solve_ivp(
        rhs,
        (0.0, p.t_max),
        [p.P0, p.F0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    P = np.clip(sol.y[0], 0.0, None)
    F = np.clip(sol.y[1], 0.0, None)
    Th = np.clip(p.P0 - P, 0.0, None)

    # Аналитические решения для нейро- и тканевого блоков
    def decay_factor(alpha, lam):
        return (1.0 - np.exp(-lam * t_eval)) / lam

    C_T = p.alpha_T * p.dose_mg * np.exp(-p.lambda_T * t_eval)
    C_E = p.alpha_E * p.dose_mg * np.exp(-p.lambda_E * t_eval)
    C_H = p.alpha_H * p.dose_mg * np.exp(-p.lambda_H * t_eval)

    if p.antidote_enabled:
        mask = t_eval >= p.antidote_time_min
        extra = np.where(
            mask,
            np.exp(-p.antidote_clearance * (t_eval - p.antidote_time_min)),
            1.0,
        )
        C_T = C_T * extra
        C_E = C_E * extra

    V = np.exp(-p.k_V * p.alpha_T * p.dose_mg * decay_factor(1, p.lambda_T))
    A = p.A0 * V
    theta_A = (A / p.K_A) / (1.0 + A / p.K_A + C_T / p.K_T)

    M = np.exp(-p.k_M * p.alpha_H * p.dose_mg * decay_factor(1, p.lambda_H))
    L = np.exp(-p.k_L * p.alpha_H * p.dose_mg * decay_factor(1, p.lambda_H))

    return SimulationResult(
        t=t_eval, C_T=C_T, C_E=C_E, C_H=C_H,
        V=V, A=A, theta_A=theta_A,
        P=P, Th=Th, F=F, M=M, L=L,
        params=p,
    )
