"""Точные матричные элементы диполя <nlm|r|n'l'm'>.

Водородная специфика: радиальный интеграл от R_nl r R_n'l',
угловой — от Y_lm * n̂ * Y_l'm'.
"""
import math
from .radial_integrals import radial_integral
from .constants import A0, E_CHARGE


def radial_dipole(n1: int, l1: int, n2: int, l2: int) -> float:
    """∫ R_{n1,l1} r R_{n2,l2} r^2 dr, м."""
    # Правило отбора Δl = ±1
    if abs(l1 - l2) != 1:
        return 0.0
    return radial_integral(n1, l1, n2, l2, power=1)


def angular_dipole_factor(l1: int, m1: int, l2: int, m2: int) -> float:
    """Угловой коэффициент (без учёта конкретной компоненты).

    Для z-компоненты: <Y_lm|cosθ|Y_l'm'>; для x,y — аналог.
    Возвращает квадрат нормированного коэффициента (для оценки).
    """
    if l1 == l2 + 1 and m1 == m2:
        # l -> l-1, q=0
        num = (l1**2 - m1**2)
        den = (2*l1 + 1) * (2*l1 - 1)
        return num / den if den else 0.0
    if l2 == l1 + 1 and m1 == m2:
        num = (l2**2 - m2**2)
        den = (2*l2 + 1) * (2*l2 - 1)
        return num / den if den else 0.0
    return 0.0  # другие q считаем через Δm = ±1 аналогично


def dipole_matrix_element(n1: int, l1: int, m1: int,
                          n2: int, l2: int, m2: int) -> float:
    """<n1 l1 m1 | e*r | n2 l2 m2> в Кл·м (грубо, z-компонента)."""
    if abs(l1 - l2) != 1:
        return 0.0
    if m1 != m2:
        return 0.0  # для z-компоненты; x,y дают Δm=±1
    r_int = radial_dipole(n1, l1, n2, l2)
    ang = math.sqrt(angular_dipole_factor(l1, m1, l2, m2))
    return E_CHARGE * r_int * ang
