"""Визуализация."""

import matplotlib.pyplot as plt
import numpy as np

from ..config import DEFAULT_CONFIG, ModelConfig
from ..core.noise import p_success, p_total


def plot_p_vs_T(cfg: ModelConfig = DEFAULT_CONFIG, p0=0.4, g=10, Tmax=30):
    Ts = np.arange(1, Tmax + 1)
    p = p_success(p0, cfg.n, g, cfg.q, cfg.gamma)
    P = [p_total(p, int(T)) for T in Ts]
    fig, ax = plt.subplots()
    ax.plot(Ts, P, marker="o")
    ax.set_xlabel("T (повторы)")
    ax.set_ylabel("P(успех)")
    ax.set_title(f"P(T), n={cfg.n}, q={cfg.q}, g={g}")
    ax.grid(True)
    return fig


def plot_cost_vs_T(cfg: ModelConfig = DEFAULT_CONFIG, Tmax=30):
    Ts = np.arange(1, Tmax + 1)
    dj = [cfg.cost_dj() for _ in Ts]
    sh = [cfg.cost_shor(int(T)) for T in Ts]
    fig, ax = plt.subplots()
    ax.plot(Ts, dj, label="DJ")
    ax.plot(Ts, sh, label="Shor+QFT")
    ax.set_xlabel("T")
    ax.set_ylabel("Cost")
    ax.set_title("Стоимость кампании")
    ax.legend()
    ax.grid(True)
    return fig


def plot_strategy_map(cfg: ModelConfig = DEFAULT_CONFIG, ngrid=50):
    from ..core.game import GameModel

    g = GameModel(cfg)
    ps = np.linspace(0, 1, ngrid)
    qs = np.logspace(-4, -1, ngrid)
    Z = np.zeros((ngrid, ngrid))
    for i, q in enumerate(qs):
        cfg.q = q
        g2 = GameModel(cfg)
        star = g2.p_theta_star()
        for j, p in enumerate(ps):
            Z[i, j] = 1.0 if p > star else 0.0
    fig, ax = plt.subplots()
    ax.imshow(Z, origin="lower", aspect="auto", extent=[0, 1, np.log10(qs[0]), np.log10(qs[-1])])
    ax.set_xlabel("p_theta")
    ax.set_ylabel("log10(q)")
    ax.set_title("Карта стратегий (1=Shor, 0=DJ)")
    return fig
