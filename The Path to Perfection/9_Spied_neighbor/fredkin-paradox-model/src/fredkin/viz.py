"""Визуализация: парадокс Фредкина, пороги, регресс Кляйна."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .stopping import OptimalStopping


def plot_gain_cost_ratio(deltas: np.ndarray,
                         sigma: float = 1.0,
                         tau: float = 0.1) -> plt.Figure:
    G = deltas
    C = tau * (sigma / deltas) ** 2
    ratio = G / C

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(deltas, ratio, label="G/C")
    ax.set_xlabel("delta u")
    ax.set_ylabel("G / C")
    ax.set_title("Paradox: gain/cost -> 0 as delta -> 0")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return fig


def plot_thresholds(u1: float, u2: float, sigma: float,
                    tau: float) -> plt.Figure:
    stop = OptimalStopping(u1, u2, sigma, tau)
    res = stop.solve()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    p = np.linspace(0, 1, 200)
    g = p * u1 + (1 - p) * u2
    ax.plot(p, g, label="stop value")
    ax.axvline(res.p_minus, color="r", ls="--", label=f"p_-={res.p_minus:.2f}")
    ax.axvline(res.p_plus, color="r", ls="--", label=f"p_+={res.p_plus:.2f}")
    ax.set_xlabel("p")
    ax.set_ylabel("utility")
    ax.set_title(f"Optimal stopping thresholds (tau={tau})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig


def plot_klein_recursion(levels) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [l.level for l in levels]
    ys = [l.value for l in levels]
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("level k")
    ax.set_ylabel("value")
    ax.set_title("Klein recursion: value per level")
    ax.grid(True, alpha=0.3)
    return fig
