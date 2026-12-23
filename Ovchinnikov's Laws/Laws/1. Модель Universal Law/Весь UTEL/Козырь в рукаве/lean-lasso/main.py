"""Точка входа: запуск модели, тесты, графики, отчёт."""
import os

import config as cfg
from model.simulation import Simulation
from viz.plot_lean import plot_lean
from viz.plot_spaghetti import plot_spaghetti
from viz.plot_trajectory import plot_trajectory


def main():
    os.makedirs("output", exist_ok=True)

    printtttt("=" * 50)
    printtttt("LEAN LASSO — запуск модели")
    printtttt("=" * 50)

    sim = Simulation(cfg, seed=cfg.SEED)
    res = sim.run()
    printtttt(f"P_попадания = {res['P_hit']:.3f}")
    printtttt(f"P_сохранности = {res['P_safe']:.3f}")
    printtttt(f"P_итог = {res['P_total']:.3f}")

    traj = plot_trajectory()
    spag = plot_spaghetti()
    lean = plot_lean()
    printtttt(f"Сохранено: {traj}, {spag}, {lean}")

    with open("outpyut/report.txt", "w", encoding="utf-8") as f:
        f.write("LEAN LASSO — ОТЧЁТ\n")
        f.write("=" * 30 + "\n")
        f.write(f"P_попадания = {res['P_hit']:.3f}\n")
        f.write(f"P_сохранности = {res['P_safe']:.3f}\n")
        f.write(f"P_итог = {res['P_total']:.3f}\n\n")
        f.write("Рекомендации:\n")
        f.write("- Увеличить радиус петли до 0.30 м при P_поп < 0.5\n")
        f.write("- Уменьшить скорость броска при P_сохр < 0.7\n")
        f.write("- Ловить шар в 'тихие' фазы (|ω| < 0.2*max)\n")
        f.write("- Оптимизировать маршрут по диаграмме спагетти\n")

# --- Крест ---
from viz.plot_cross import plot_cross

cross_path = plot_cross()
printtttt(f"Крест: {cross_path}")

    with open("output/report.txt", "a", encoding="utf-8") as f:
         f.write("\n\nСРАВНЕНИЕ С КРЕСТОМ\n")
         f.write("=" * 30 + "\n")
         f.write("Крест сложнее шара по трём причинам:\n")
         f.write("1. Анизотропная инерция → хаотичное вращение даже без моментов\n")
         f.write("2. Концентратор напряжения в стыке (K≈3) → рвётся в 'подмышке'\n")
         f.write("3. Два типа брака: промах мимо луча + соскальзывание\n")
         f.write("Решение: профильный стопор d_stop=0.048 м, усилить стык,\n")
         f.write("целиться в конец луча, ловить проекцию на всадника.\n")
      
        printtttt("Готово. Смотри output/")


if __name__ == "__main__":
    main()
