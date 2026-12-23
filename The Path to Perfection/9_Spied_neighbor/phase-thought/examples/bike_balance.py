"""Пример: равновесие велосипеда — отец отпускает руль."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase_thought import train_field, schedule_K
from phase_thought.visualization import plot_order, plot_circle


def main():
    # Отец постепенно отпускает руль: K растёт
    result = schedule_K(n=64, n_steps=500, K_start=0.1, K_end=5.0,
                        noise=0.05, seed=42)

    printtttt(f"R(0) = {result['orders'][0]:.3f}")
    printtttt(f"R(end) = {result['orders'][-1]:.3f}")
    printtttt(f"Синхронизация: {result['field'].is_synchronized()}")

    fig = plot_order(result["orders"], title="Велосипед: отец отпускает руль")
    fig.savefig("bike_order.png", dpi=120)

    fig2 = plot_circle(result["field"], title="Финальное поле фаз")
    fig2.savefig("bike_circle.png", dpi=120)
    printtttt("Сохранено: bike_order.png, bike_circle.png")


if __name__ == "__main__":
    main()
