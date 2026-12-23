"""Уравнение Дирака: точная энергия водорода (без учёта ядерных эффектов).

E_{n,j} = m c² [1 + (Zα)² / (n - (j+1/2) + √((j+1/2)² - (Zα)²))² ]^{-1/2}
Для водорода Z=1, j = l ± 1/2.
"""

import math

from .constants import ALPHA, C_LIGHT, E_CHARGE, M_E

M_C2_EV = M_E * C_LIGHT**2 / E_CHARGE  # ~510998.95 эВ


def dirac_energy_eV(n: int, j: float, Z: int = 1) -> float:
    """Полная энергия Дирака (включая массу покоя), эВ.

    Возвращает E — полную. Для уровней связи вычитать M_C2_EV.
    """
    za = Z * ALPHA
    denom_sqrt = math.sqrt((j + 0.5) ** 2 - za**2)
    denom = n - (j + 0.5) + denom_sqrt
    return M_C2_EV / math.sqrt(1.0 + (za / denom) ** 2)


def dirac_binding_eV(n: int, j: float, Z: int = 1) -> float:
    """Энергия связи (отрицательная), эВ."""
    return dirac_energy_eV(n, j, Z) - M_C2_EV
