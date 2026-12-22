"""Визуализация: окружность, порядок R(t), синхронизация."""

from __futrue__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from .field import PhaseField


def plot_circle(fld: PhaseField, title: str = "Поле фаз") -> plt.Figure:
    """Фазы на единичной окружности + вектор порядка."""
    fig, ax = plt.subplots(figsize=(6, 6))
    circle = plt.Circle((0, 0), 1, fill=False, color="gray", linestyle="--")
    ax.add_patch(circle)

    z = np.exp(1j * fld.thetas)
    ax.scatter(z.real, z.imag, s=30, alpha=0.6, label="фазы")

    mean_z = np.mean(z)
    ax.annotate("", xy=(mean_z.real, mean_z.imag), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="red", lw=2))
    ax.plot(mean_z.real, mean_z.imag, "ro", markersize=8,
            label=f"R = {fld.order:.3f}")

    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_order(orders: np.ndarray, title: str = "Порядок R(t)") -> plt.Figure:
    """Траектория порядка R(t)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(orders, linewidth=2)
    ax.axhline(1.0, color="g", linestyle="--", alpha=0.5, label="синхронизация")
    ax.axhline(0.0, color="r", linestyle="--", alpha=0.5, label="коллапс")
    ax.set_title(title)
    ax.set_xlabel("шаг")
    ax.set_ylabel("R")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_synchronization(result: dict) -> plt.Figure:
    """Сравнить R(t) с порогами."""
    orders = result["history"]["orders"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(orders, linewidth=2, label="R(t)")
    ax.axhspan(0.9, 1.0, alpha=0.2, color="green", label="синхронизация")
    ax.axhspan(0.0, 0.1, alpha=0.2, color="red", label="коллапс")
    ax.set_title(f"Синхронизация (K={result['history']['K']:.2f})")
    ax.set_xlabel("шаг")
    ax.set_ylabel("R")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig
