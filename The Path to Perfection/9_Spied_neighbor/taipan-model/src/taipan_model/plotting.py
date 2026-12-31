"""Визуализация результатов модели."""

import matplotlib.pyplot as plt
from .model import SimulationResult
from .thresholds import death_time


def plot_all(res: SimulationResult, save_path: str | None = None):
    p = res.params
    info = death_time(res)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle("Taipan bite model (educational)")

    axes[0, 0].plot(res.t, res.C_T, label="C_T neurotoxin")
    axes[0, 0].plot(res.t, res.C_E, label="C_E procoagulant")
    axes[0, 0].plot(res.t, res.C_H, label="C_H PLA2")
    axes[0, 0].set_title("Venom concentrations")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(res.t, res.theta_A, label="theta_A")
    axes[0, 1].axhline(p.theta_crit, color="r", ls="--", label="crit")
    axes[0, 1].set_title("Neuromuscular block")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(res.t, res.P, label="Prothrombin")
    axes[1, 0].plot(res.t, res.Th, label="Thrombin")
    axes[1, 0].set_title("Coagulation cascade")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(res.t, res.F, label="Fibrinogen")
    axes[1, 1].axhline(p.F_crit, color="r", ls="--", label="crit")
    axes[1, 1].set_title("Fibrinogen depletion")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    axes[2, 0].plot(res.t, res.M, label="Membranes")
    axes[2, 0].plot(res.t, res.L, label="Collagen")
    axes[2, 0].axhline(p.M_crit, color="r", ls="--", label="crit")
    axes[2, 0].set_title("Tissue damage")
    axes[2, 0].legend()
    axes[2, 0].grid(True)

    axes[2, 1].axis("off")
    text = (
        f"t_death = {info['t_death']}\n"
        f"cause   = {info['cause']}\n"
        f"details = {info['details']}"
    )
    axes[2, 1].text(0.05, 0.5, text, fontsize=10, va="center")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
