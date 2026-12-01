"""Визуализация (НОВОЕ)."""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .foot import foot_response
from .metrics import compute_metrics
from .model import simulate
from .params import PRESETS, Params


def plot_force_curves(names, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names:
        r = simulate(PRESETS[n])
        ax.plot(r.t * 1000, r.Fg, label=n)
    ax.set_xlabel("время, мс")
    ax.set_ylabel("сила реакции опоры, Н")
    ax.set_title("Сила реакции опоры по пресетам")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(out_dir, "force_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_sweep(out_dir, base: Params = None):
    base = base or Params()
    ks = np.linspace(1.0e5, 5.0e5, 9)
    rows = {"tuned": [], "fixed": []}
    for mode, beta in (("tuned", base.beta), ("fixed", 0.0)):
        for k in ks:
            m = compute_metrics(simulate(base.with_(k_s=k, beta=beta)))
            rows[mode].append(m)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for mode, m in rows.items():
        axs[0].plot(ks / 1e3, [x["loading_rate_N_s"] / 1e3 for x in m], marker="o", label=mode)
        axs[1].plot(ks / 1e3, [x["peak_force_BW"] for x in m], marker="o", label=mode)
        axs[2].plot(ks / 1e3, [x["leg_stiffness_N_m"] / 1e3 for x in m], marker="o", label=mode)
    for ax, yl in zip(axs, ["скорость нарастания, кН/с", "пик силы, вес тела", "жёсткость ноги, кН/м"]):
        ax.set_xlabel("жёсткость подошвы k_s, кН/м")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Влияние жёсткости подошвы: с мышечной настройкой и без")
    path = os.path.join(out_dir, "sweep_ks.png")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_foot(names, out_dir):
    fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, names):
        f = foot_response(simulate(PRESETS[n]))
        ax.stackplot(f.t * 1000, f.tau_shoe, f.tau_fascia, f.tau_muscle, labels=["подошва", "фасция", "мышца"])
        ax.set_title(n)
        ax.set_xlabel("время, мс")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("момент в МТР, Н·м")
    axs[0].legend(loc="upper left")
    path = os.path.join(out_dir, "foot_torque_share.png")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
