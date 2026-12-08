"""Дашборд: все графики вместе."""

import matplotlib.pyplot as plt

from ..config import DEFAULT_CONFIG, ModelConfig
from .plots import plot_cost_vs_T, plot_p_vs_T, plot_strategy_map


def dashboard(cfg: ModelConfig = DEFAULT_CONFIG):
    figs = [plot_p_vs_T(cfg), plot_cost_vs_T(cfg), plot_strategy_map(cfg)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, f in zip(axes, figs):
        for line in f.axes[0].lines:
            ax.plot(line.get_xdata(), line.get_ydata(), label=line.get_label())
        ax.set_title(f.axes[0].get_title())
        ax.grid(True)
    plt.tight_layout()
    return fig
