"""Discrete energy levels of hydrogen: E_n = -E_I / n^2."""

from .constants import A0, E_I_EV


def energy_level(n: int) -> float:
    """Энергия n-го уровня, эВ. n >= 1."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return -E_I_EV / n**2


def radius_n(n: int) -> float:
    """Радиус n-й боровской орбиты, м."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return A0 * n**2


def level_l_degeneracy(n: int) -> int:
    """Вырождение уровня по (l, m): n^2."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return n * n
