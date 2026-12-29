"""Фундаментальные законы: масса, энергия, энтропия, загрязнение."""
from dataclasses import dataclass
import numpy as np


@dataclass
class PhysicsState:
    m_o: float          # масса огурца, кг
    c: float            # загрязнение поверхности, усл. ед.
    E_total: float      # суммарная энергия субъектов, Дж
    S_total: float      # суммарная энтропия, Дж/К


def mass_balance(m0: float, eaten: float, lost: float) -> float:
    """Закон сохранения массы: m0 = eaten + lost + остаток."""
    remaining = m0 - eaten - lost
    if remaining < -1e-12:
        raise ValueError("Нарушение закона сохранения массы: съедено больше, чем было.")
    return max(remaining, 0.0)


def energy_transfer(m_eaten: float, q_o: float, eta: float) -> float:
    """E = eta * m * q. eta < 1 (второе начало)."""
    if not (0.0 < eta < 1.0):
        raise ValueError("КПД eta должен быть в (0,1) — второе начало термодинамики.")
    return eta * m_eaten * q_o


def entropy_production(Q_diss: float, T: float, sigma: float) -> float:
    """dS/dt = Q/T + sigma >= 0."""
    if T <= 0:
        raise ValueError("Абсолютная температура должна быть > 0.")
    return Q_diss / T + sigma


def contamination_dynamics(c0: float, k_deg: float, t: float,
                           c_contam: float = 0.0) -> float:
    """dc/dt = -k*c + c_contam -> c(t) = c0*e^{-kt} + c_contam*(1-e^{-kt})/k."""
    if k_deg <= 0:
        raise ValueError("k_deg должен быть > 0.")
    return c0 * np.exp(-k_deg * t) + (c_contam / k_deg) * (1 - np.exp(-k_deg * t))


def washing_time(c0: float, c_dop: float, k_deg: float) -> float:
    """t* = (1/k) ln(c0/c_dop)."""
    if c0 <= c_dop:
        return 0.0
    return float(np.log(c0 / c_dop) / k_deg)
