"""Визуализация: конус, точка b, разделяющая гиперплоскость (2D/3D)."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def plot_farkas_2d(A, b, result, ax=None):
    """
    Рисует для 2D:
      - конус, порождённый столбцами A (если A: m x 2, конус в R^m — тут m=2)
      - точку b
      - если есть y: линию y^T z = 0 и показывает, что y^T b < 0
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    if A.shape[1] != 2 or A.shape[0] != 2:
        raise ValueError("plot_farkas_2d ожидает A 2x2 и b длины 2")

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    # Конус от столбцов A: {A x : x in R^2} — если столбцы независимы, это вся плоскость.
    # Для наглядности рисуем лучи по столбцам и их положительные комбинации.
    cols = [A[:, 0], A[:, 1]]
    t = np.linspace(-3, 3, 200)
    for i, c in enumerate(cols):
        ax.plot(t * c[0], t * c[1], label=f"столбец {i+1}", alpha=0.5)

    # Точка b
    ax.scatter([b[0]], [b[1]], color="red", zorder=5, label="b")

    # Разделяющая прямая y^T z = 0
    if result.y is not None:
        y = result.y
        # прямая: y0*z0 + y1*z1 = 0
        if abs(y[1]) > 1e-12:
            z0 = np.linspace(-5, 5, 200)
            z1 = -(y[0] * z0) / y[1]
            ax.plot(z0, z1, "--", color="green", label="y^T z = 0")
        elif abs(y[0]) > 1e-12:
            ax.axvline(0, linestyle="--", color="green", label="y^T z = 0")

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Farkas: {result.kind}")
    return ax
