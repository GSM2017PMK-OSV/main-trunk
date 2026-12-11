"""8 видов потерь Lean — столбчатая диаграмма."""

import os

import matplotlib.pyplot as plt
from model.lean import LeanAnalyzer


def plot_lean(out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    la = LeanAnalyzer(
        path_xy=[(0, 0), (1, 0.5), (2, -0.3), (3, 0.2), (4, 0)],
        optimal_len=4.0,
        optimal_tension=5.0,
        rope_len=12.0,
        rope_opt=10.0,
        n_defects=2,
        quiet_used=3,
        quiet_total=10,
        hand_speed=1.2,
        transport=0.8,
    )
    losses = la.losses()

    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(losses.keys())
    values = list(losses.values())
    bars = ax.barh(names, values, color="steelblue")
    ax.bar_label(bars, fmt="%.2f")
    ax.set_title(f"8 видов потерь Lean (L_total = {sum(values):.2f})")
    ax.set_xlabel("Величина потери")
    ax.grid(alpha=0.3, axis="x")

    path = os.path.join(out_dir, "lean_losses.png")
    plt.savefig(path, dpi=120)
    plt.close()
    return path
