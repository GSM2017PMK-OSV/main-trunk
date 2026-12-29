"""Визуализация траекторий и результатов."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .physics import contamination_dynamics
from .model import CucumberModel


def plot_contamination(c0, k_deg, c_dop, t_wash, path="contamination.png"):
    t = np.linspace(0, t_wash * 1.5 + 1e-6, 200)
    c = contamination_dynamics(c0, k_deg, t)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, c, label="c(t)")
    ax.axhline(c_dop, color="red", ls="--", label="c_dop")
    ax.axvline(t_wash, color="green", ls=":", label=f"t*={t_wash:.2f}")
    ax.set_xlabel("t, с"); ax.set_ylabel("загрязнение")
    ax.set_title("Динамика загрязнения огурца")
    ax.legend(); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def plot_shares(solution, path="shares.png"):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(len(solution.shares)), solution.shares, color="olivedrab")
    ax.set_xlabel("агент"); ax.set_ylabel("доля огурца")
    ax.set_title("Оптимальное распределение (Парето)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def demo_plots(model: CucumberModel):
    sol = model.solve()
    p = model.params
    return [
        plot_contamination(p.c0, p.k_deg, p.c_dop, sol.t_wash),
        plot_shares(sol),
    ]
