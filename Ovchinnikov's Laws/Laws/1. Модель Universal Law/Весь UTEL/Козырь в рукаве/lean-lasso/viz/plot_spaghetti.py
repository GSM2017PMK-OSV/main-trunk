"""Диаграмма спагетти: реальный vs оптимальный маршрут."""

import os

import matplotlib.pyplot as plt
import numpy as np


def plot_spaghetti(out_dir="output", seed=42):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Реальный хаотичный маршрут всадника
    n = 40
    real = np.cumsum(rng.normal(0, 0.4, size=(n, 2)), axis=0)
    # Оптимальный: прямая от старта к финишу
    opt = np.linspace(real[0], real[-1], n)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(
        real[:, 0],
        real[:, 1],
        "-o",
        ms=3,
        lw=1.2,
        color="tomato",
        label=f"Реальный маршрут ({np.sum(np.linalg.norm(np.diff(real, axis=0), axis=1)):.2f} м)",
    )
    ax.plot(
        opt[:, 0],
        opt[:, 1],
        "--",
        lw=2,
        color="seagreen",
        label=f"Оптимальный ({np.sum(np.linalg.norm(np.diff(opt, axis=0), axis=1)):.2f} м)",
    )
    ax.scatter(*real[0], s=120, marker="s", color="black", label="Старт")
    ax.scatter(*real[-1], s=120, marker="*", color="gold", edgecolor="k", label="Финиш")
    ax.set_title("Диаграмма спагетти")
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")

    path = os.path.join(out_dir, "spaghetti.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return path
