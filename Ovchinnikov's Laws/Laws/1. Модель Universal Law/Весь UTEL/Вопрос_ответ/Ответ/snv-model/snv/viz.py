"""Визуализация."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import Params, forgetting_rate

LABELS = ["w1 штрихи", "w2 компоненты", "w3 редкость", "w4 образность", "w5 повторы"]


def plot_convergence(history, path="output/convergence.png"):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    W = np.array([h[0][:5] for h in history])
    L = [h[1] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, l in enumerate(LABELS):
        ax[0].plot(W[:, i], label=l)
    ax[0].set_title("Сходимость весов")
    ax[0].set_xlabel("итерация")
    ax[0].legend(fontsize=8)
    ax[1].plot(L)
    ax[1].set_title("Функция потерь")
    ax[1].set_xlabel("итерация")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_forgetting(D_values, p: Params, path="output/forgetting.png", days=30):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = np.linspace(0, days, 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for D in D_values:
        ax.plot(t, np.exp(-forgetting_rate(D, 1, p) * t), label=f"D={D:.2f}")
    ax.set_xlabel("дни")
    ax.set_ylabel("освоенность m(t)")
    ax.legend()
    ax.set_title("Кривые забывания")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_difficulty(names, D, path="output/difficulty.png"):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    order = np.argsort(D)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([names[i] for i in order], [D[i] for i in order])
    ax.set_ylabel("D")
    ax.set_title("Сложность")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
