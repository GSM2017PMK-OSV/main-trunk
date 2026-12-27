"""
n-мерная визуализация через проекции.

Идея: конус C = {A x} и точку b живут в R^m. Рисуем 2D-проекции
на выбранные пары координат (или на случайные ортогональные плоскости).
Сертификат y при этом проецируется как линейный функционал.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations


def _project(P, basis):
    """P: (k, m) точки; basis: (2, m) ортонормированные векторы."""
    return P @ basis.T


def random_orthonormal_basis(m, rng=None):
    rng = rng or np.random.default_rng(0)
    M = rng.standard_normal((2, m))
    Q, _ = np.linalg.qr(M.T)
    return Q[:, :2].T  # (2, m)


def coordinate_basis(m, i, j):
    B = np.zeros((2, m))
    B[0, i] = 1.0
    B[1, j] = 1.0
    return B


def plot_projection(A, b, result, basis, ax=None, n_samples=400, scale=3.0):
    """
    Рисует проекцию конуса (облако точек A x для случайных x),
    точку b и (если есть y) линию y^T z = 0 в проекции.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    m, n = A.shape
    if basis.shape != (2, m):
        raise ValueError("basis должен быть (2, m)")

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    rng = np.random.default_rng(1)
    X = rng.standard_normal((n_samples, n)) * scale
    P = A @ X.T                    # (m, n_samples)
    Q = _project(P.T, basis)       # (n_samples, 2)
    ax.scatter(Q[:, 0], Q[:, 1], s=4, alpha=0.2, label="конус (проекция)")

    bq = _project(b.reshape(1, -1), basis)[0]
    ax.scatter([bq[0]], [bq[1]], color="red", zorder=5, label="b")

    if result.y is not None:
        y = result.y
        yq = _project(y.reshape(1, -1), basis)[0]
        # В проекции разделяющая гиперплоскость — линия yq·z = 0
        if abs(yq[1]) > 1e-12:
            z0 = np.linspace(-5, 5, 200)
            z1 = -(yq[0] * z0) / yq[1]
            ax.plot(z0, z1, "--", color="green", label="y^T z = 0 (проекция)")
        elif abs(yq[0]) > 1e-12:
            ax.axvline(0, linestyle="--", color="green")

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(f"Проекция: {result.kind}")
    return ax


def plot_all_coordinate_projections(A, b, result, max_pairs=6):
    """Сетка 2D-проекций по всем парам координат (до max_pairs)."""
    m = A.shape[0]
    pairs = list(combinations(range(m), 2))[:max_pairs]
    if not pairs:
        raise ValueError("Нужно m >= 2 для проекций по координатам")
    ncols = 2
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (i, j) in zip(axes, pairs):
        basis = coordinate_basis(m, i, j)
        plot_projection(A, b, result, basis, ax=ax)
        ax.set_title(f"проекция ({i},{j}) — {result.kind}")
    for ax in axes[len(pairs):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
