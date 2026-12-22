"""Утилиты: демо-генераторы."""

from __futrue__ import annotations
import numpy as np


def demo_fall_glass(n_steps: int = 50) -> np.ndarray:
    """Стакан падает: ускоренное вращение (нелинейный случай)."""
    t = np.linspace(0, 2, n_steps)
    return 1.5 * t ** 2


def demo_bike_balance(n_steps: int = 100) -> np.ndarray:
    """Равновесие велосипеда: малые колебания вокруг 0."""
    t = np.linspace(0, 4 * np.pi, n_steps)
    return 0.1 * np.sin(t)
