"""Стопа: МТР-сустав, лебёдка, жёсткость подошвы на изгиб.

Баланс моментов — ДУБЛИКАТ (сессия), блок 3:
  F_g d(t) = k_theta th + r_w T + tau_m,  T = k_pf r_w th
Здесь мышца моделируется как параллельная пружина k_mtp*a, поэтому
  th = tau_g / (k_theta + k_pf r_w^2 + k_mtp a)  — НОВОЕ (упрощение).
Профиль центра давления CoP по времени (линейный от пятки к носку) — НОВОЕ.
"""

from dataclasses import dataclass

import numpy as np

from .model import Result


@dataclass
class FootResponse:
    t: np.ndarray
    tau_ground: np.ndarray
    theta: np.ndarray
    tau_shoe: np.ndarray
    tau_fascia: np.ndarray
    tau_muscle: np.ndarray
    fascia_tension: np.ndarray
    fascia_energy: np.ndarray


def foot_response(res: Result) -> FootResponse:
    p = res.params
    phase = res.t / res.t[-1]
    x_cop = p.foot_len * phase
    arm = np.maximum(x_cop - p.mtp_frac * p.foot_len, 0.0)
    tau_g = res.Fg * arm
    k_f = p.k_pf * p.r_w**2
    k_m = p.k_mtp * res.a
    k_tot = p.k_theta + k_f + k_m
    theta = tau_g / k_tot
    tau_shoe = p.k_theta * theta
    tau_f = k_f * theta
    tau_m = k_m * theta
    T = p.k_pf * p.r_w * theta
    E = 0.5 * p.k_pf * (p.r_w * theta) ** 2
    return FootResponse(res.t, tau_g, theta, tau_shoe, tau_f, tau_m, T, E)
