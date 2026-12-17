"""Правила отбора и интенсивности (дипольное приближение).

Водород: <n l m|r|n' l' m'> != 0  <=>  Δl = ±1.
"""
import math
from .constants import E_CHARGE, EPS0, HBAR, C_LIGHT, M_E, E_I_EV
from .series import wavenumber


def allowed_transition(l_from: int, l_to: int) -> bool:
    """Δl = ±1."""
    return abs(l_from - l_to) == 1


def einstein_A(k: int, n: int, l_k: int, l_n: int) -> float:
    """Коэффициент Эйнштейна A_{nk}, с^-1 (приближение — оценка
    через характерный дипольный момент r_{nk} ~ a0 * n^2).

    Точное значение требует радиальных интегралов; здесь
    даётся масштабная оценка для демонстрации модели.
    """
    if not allowed_transition(l_n, l_k):
        return 0.0
    omega = 2 * math.pi * C_LIGHT * wavenumber(k, n)
    # Характерный масштаб r_{nk} ~ a0 * n^2 (грубая оценка)
    r_scale = 5.29177e-11 * n**2
    d = E_CHARGE * r_scale
    pref = omega**3 / (3 * math.pi * EPS0 * HBAR * C_LIGHT**3)
    return pref * d**2


def series_intensity(k: int, n_max: int = 12) -> float:
    """Суммарная масштабная интенсивность серии k (произвольные ед.)."""
    total = 0.0
    for n in range(k + 1, n_max + 1):
        omega = 2 * math.pi * C_LIGHT * wavenumber(k, n)
        total += omega * einstein_A(k, n, l_k=0, l_n=1)
    return total
