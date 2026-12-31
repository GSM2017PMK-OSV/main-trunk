from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def plot_dynamics(history: dict, names: list[str], path: str = "dynamics.png") -> None:
    t = np.array(history["t"])
    n = np.array(history["n"])
    p = np.array(history["p"])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for i, name in enumerate(names):
        axes[0].plot(t, n[:, i], label=name)
        axes[1].plot(t, p[:, i], label=name)
    axes[0].set_ylabel("биомасса")
    axes[1].set_ylabel("страх")
    axes[1].set_xlabel("t")
    axes[0].legend()
    axes[0].set_title("Динамика дома")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_zones(history: dict, names: list[str], zones: list[str], path: str = "zones.png") -> None:
    t = np.array(history["t"])
    h = np.array(history["h"])
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, name in enumerate(names):
        ax.plot(t, h[:, i], label=name, drawstyle="steps-post")
    ax.set_yticks(range(len(zones)))
    ax.set_yticklabels(zones)
    ax.set_xlabel("t")
    ax.legend()
    ax.set_title("Выбор зон")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
