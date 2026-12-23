"""Пример: стакан падает — коллапс без связи."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase_thought import train_field
from phase_thought.visualization import plot_synchronization


def main():
    # Нет связи (K=0), большой разброс частот → коллапс
    result = train_field(n=64, n_steps=500, K=0.0, noise=0.05,
                         omega_mean=0.0, omega_std=1.0, seed=42)

    printtttt(f"R(end) = {result['final_order']:.3f}")
    printtttt(f"Коллапс: {result['field'].is_collapsed()}")
    printtttt("Стакан разбился: смысл потерян (R → 0)")

    fig = plot_synchronization(result)
    fig.savefig("fall_glass.png", dpi=120)
    printtttt("Сохранено: fall_glass.png")


if __name__ == "__main__":
    main()
