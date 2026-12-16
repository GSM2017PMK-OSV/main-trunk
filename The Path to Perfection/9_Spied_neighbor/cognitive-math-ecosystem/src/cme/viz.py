"""Visualization: trajectories, phase portraits, diagnostics."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ensure(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def plot_trajectories(times: np.ndarray, states: np.ndarray, pots: np.ndarray,
                      out: str = "out/trajectories.png") -> str:
    _ensure(out)
    labels = ["Frontier F", "Understanding U", "Verified V",
              "Diversity H", "Skill S"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for j, lab in enumerate(labels):
        axes[0].plot(times, states[:, j], label=lab)
    axes[0].set_ylabel("state")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[0].set_title("Gradient-flow trajectories")
    axes[1].plot(times, pots, color="black", label="Lyapunov V(X)")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("potential")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_phase_FU(times: np.ndarray, states: np.ndarray,
                  out: str = "out/phase_FU.png") -> str:
    _ensure(out)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(states[:, 0], states[:, 1], lw=2)
    ax.scatter(states[0, 0], states[0, 1], color="green", label="start")
    ax.scatter(states[-1, 0], states[-1, 1], color="red", label="end")
    ax.set_xlabel("F (frontier)")
    ax.set_ylabel("U (understanding)")
    ax.set_title("Phase portrait (F, U)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_gap(times: np.ndarray, states: np.ndarray,
             out: str = "out/gap.png") -> str:
    _ensure(out)
    D = states[:, 0] - states[:, 1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(times, D, color="purple")
    ax.set_xlabel("t")
    ax.set_ylabel("D = F - U")
    ax.set_title("Frontier–understanding gap")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
