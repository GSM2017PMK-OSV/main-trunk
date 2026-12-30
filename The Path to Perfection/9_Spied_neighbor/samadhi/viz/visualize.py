"""Визуализация траектории сознания к самадхи."""

from __future__ import annotations

import matplotlib.pyplot as plt

from samadhi.trainer import train


def plot_trajectory(
    model=None,
    report=None,
    steps: int = 300,
    lr: float = 0.08,
    noise: float = 0.0,
    seed: int = 42,
    save_path: str | None = None,
) -> None:
    """Построить график траектории сознания."""
    if model is None:
        model, report = train(steps=steps, lr=lr, noise=noise, seed=seed)
    hist = model.history
    if not hist:
        raise ValueError("model.history is empty — run meditate() first")

    xs = [h["step"] for h in hist]
    conc = [h["concentration"] for h in hist]
    subj = [h["subject_self"] for h in hist]
    entr = [h["entropy"] for h in hist]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(xs, conc, color="tab:blue")
    axes[0].set_ylabel("Концентрация")
    title = "Траектория сознания → самадхи"
    if report is not None:
        title += f" (уровень: {report.final_level.value})"
    axes[0].set_title(title)
    axes[0].grid(alpha=0.3)

    axes[1].plot(xs, subj, color="tab:red")
    axes[1].set_ylabel("«Я» (subject_self)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(xs, entr, color="tab:green")
    axes[2].set_ylabel("Энтропия внимания")
    axes[2].set_xlabel("Шаг медитации")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
    plt.show()


if __name__ == "__main__":
    plot_trajectory()
