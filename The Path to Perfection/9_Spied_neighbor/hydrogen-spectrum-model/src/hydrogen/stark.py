"""Эффект Штарка: сдвиг в электрическом поле E.

Первый порядок (линейный): только для вырожденных состояний,
ΔE ~ (3/2) n e a0 E * (n1 - n2).
Второй порядок (квадратичный) для основного состояния:
ΔE ~ -(1/4) α_d E², α_d — поляризуемость.
"""

from .constants import A0, E_CHARGE, EPS0

# Поляризуемость водорода в основном состоянии (в единицах a0^3)
ALPHA_POL_1S = 4.5  # * 4πε0 a0^3 — известное значение


def stark_quadratic_ground_eV(E_field_V_m: float) -> float:
    """Квадратичный Штарк основного состояния, эВ."""
    alpha_d = ALPHA_POL_1S * 4 * EPS0 * 3.141592653589793 * A0**3
    dE_J = -0.5 * alpha_d * E_field_V_m**2
    return dE_J / E_CHARGE


def stark_linear_estimate_eV(n: int, E_field_V_m: float) -> float:
    """Оценка порядка линейного Штарка для n-го уровня, эВ."""
    # Характерный диполь ~ n^2 e a0
    d = n**2 * E_CHARGE * A0
    return d * E_field_V_m / E_CHARGE  # ~ n^2 a0 E в эВ (если E в В/м)
