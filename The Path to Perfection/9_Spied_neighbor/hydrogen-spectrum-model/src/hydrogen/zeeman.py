"""Эффект Зеемана: расщепление в магнитном поле B.

Нормальный Зееман: ΔE = μ_B * B * m_l
Аномальный (с учётом спина): ΔE = g_J μ_B B m_J
"""
from .constants import E_CHARGE, M_E, HBAR

# Магнетон Бора
MU_B = E_CHARGE * HBAR / (2 * M_E)   # Дж/Тл


def zeeman_normal_eV(m_l: int, B_T: float) -> float:
    """Сдвиг, эВ, нормальный Зееман."""
    dE_J = MU_B * B_T * m_l
    return dE_J / E_CHARGE


def lande_g(j: float, l: int, s: float = 0.5) -> float:
    """Фактор Ланде g_J."""
    return 1.0 + (j * (j + 1) + s * (s + 1) - l * (l + 1)) / (2 * j * (j + 1))


def zeeman_anomalous_eV(j: float, l: int, m_j: float, B_T: float) -> float:
    """Сдвиг, эВ, аномальный Зееман."""
    g = lande_g(j, l)
    return MU_B * B_T * g * m_j / E_CHARGE


def zeeman_pattern(n: int, l: int, B_T: float) -> list[float]:
    """Список сдвигов для всех m_j при данных n, l, B."""
    out = []
    j = l - 0.5 if l > 0 else 0.5
    for j_val in (j, l + 0.5) if l > 0 else (0.5,):
        for m_j in [j_val - k for k in range(int(2 * j_val) + 1)]:
            out.append(zeeman_anomalous_eV(j_val, l, m_j, B_T))
    return out
