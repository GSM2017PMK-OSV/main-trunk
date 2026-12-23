"""
Демонстрация работы ЕМДТД.
"""

from viz.visualize import plot_all

from src.invariant import archimedes_invariant
from src.model import AntihydraModel
from src.topology import APP_Topology


def main():
    ("=" * 50)
    ("ЕМДТД: Демонстрация")
    ("=" * 50)

    # 1. Модель
    ("\n[1] Запуск модели Antihydra (100 шагов)...")
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    (f"    Конечное состояние: n={model.n}, c={model.c}")
    (f"    Остановка? {model.is_halted()}")

    # 2. Инвариант
    ("\n[2] Проверка инварианта...")
    I_final = archimedes_invariant(model.n, model.c)
    (f"    I(n, c) = {I_final}")

    # 3. Топология
    ("\n[3] Топология АПП...")
    topo = APP_Topology()
    epsilon = topo.compute_anomaly(anomaly_count=10, total_count=100)
    (f"    Аномальность: {epsilon:.2f}")
    (f"    Прорыв? {topo.apply_kuhn_operator(epsilon)}")

    # 4. Визуализация
    ("\n[4] Генерация графиков...")
    plot_all(steps=200, save_path="viz/outputs/emdtd_visualization.png")

    ("\n" + "=" * 50)
    ("Готово! Проверьте viz/outputs/")
    ("=" * 50)


if __name__ == "__main__":
    main()
