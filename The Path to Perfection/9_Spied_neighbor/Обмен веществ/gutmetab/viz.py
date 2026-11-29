"""Visualization. [DUPLICATE] hysteresis and threshold plots mirror the session figures;
[NEW] state-trajectory plot."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from .model import Params, rhs
from .scenarios import critical_stress, hysteresis_sweep


def plot_hysteresis(path, Fs=(0.4, 0.6, 1.0), Ts=None):
    Ts = np.linspace(0, 2.5, 51) if Ts is None else Ts
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for F in Fs:
        up, dn = hysteresis_sweep(F, Ts)
        (l,) = ax.plot(Ts, up[:, 1], label=f"F={F} up")
        ax.plot(Ts, dn[:, 1], "--", color=l.get_color())
    ax.set_xlabel("stress T")
    ax.set_ylabel("inflammation I")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_thresholds(path, Fs=(0.4, 0.5, 0.6, 0.8, 1.0), As=(0, 0.3, 0.6, 0.9)):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for A in As:
        ax.plot(Fs, [critical_stress(F, A) for F in Fs], "o-", label=f"A={A}")
    ax.set_xlabel("fiber F")
    ax.set_ylabel("critical stress T*")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_trajectory(path, x0, F, T, Ab=0.0, t_end=60):
    sol = solve_ivp(rhs, [0, t_end], x0, args=(F, T, Ab, Params()), dense_output=True)
    t = np.linspace(0, t_end, 400)
    y = sol.sol(t)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, n in enumerate("BICAG"):
        ax.plot(t, y[i], label=n)
    ax.set_xlabel("time (a.u.)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
