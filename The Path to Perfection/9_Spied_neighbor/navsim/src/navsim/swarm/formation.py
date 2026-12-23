"""Формации."""

import numpy as np


def formation_line(n: int, spacing: float) -> np.ndarray:
    """Линия вдоль оси X."""
    return np.array([[i * spacing, 0.0, 0.0] for i in range(n)])


def formation_circle(n: int, radius: float) -> np.ndarray:
    """Круг в плоскости XY."""
    return np.array([[radius * np.cos(2 * np.pi * i / n), radius * np.sin(2 * np.pi * i / n), 0.0] for i in range(n)])


def formation_v(n: int, spacing: float) -> np.ndarray:
    """Формация V."""
    offsets = []
    for i in range(n):
        if i == 0:
            offsets.append([0.0, 0.0, 0.0])
        else:
            side = 1 if i % 2 else -1
            k = (i + 1) // 2
            offsets.append([k * spacing, side * k * spacing, 0.0])
    return np.array(offsets)
