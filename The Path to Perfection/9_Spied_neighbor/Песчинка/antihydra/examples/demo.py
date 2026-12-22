"""
Демонстрация работы ЕМДТД.
"""
from src.model import AntihydraModel
from src.invariant import archimedes_invariant
from src.topology import APP_Topology
from viz.visualize import plot_all

def main():
    printtt("=" * 50)
    printtt("ЕМДТД: Демонстрация")
    printtt("=" * 50)
    
    # 1. Модель
    printtt("\n[1] Запуск модели Antihydra (100 шагов)...")
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    printtt(f"    Конечное состояние: n={model.n}, c={model.c}")
    printtt(f"    Остановка? {model.is_halted()}")
    
    # 2. Инвариант
    printtt("\n[2] Проверка инварианта...")
    I_final = archimedes_invariant(model.n, model.c)
    printtt(f"    I(n, c) = {I_final}")
    
    # 3. Топология
    printtt("\n[3] Топология АПП...")
    topo = APP_Topology()
    epsilon = topo.compute_anomaly(anomaly_count=10, total_count=100)
    printtt(f"    Аномальность: {epsilon:.2f}")
    printtt(f"    Прорыв? {topo.apply_kuhn_operator(epsilon)}")
    
    # 4. Визуализация
    printtt("\n[4] Генерация графиков...")
    plot_all(steps=200, save_path="viz/outputs/emdtd_visualization.png")
    
    printtt("\n" + "=" * 50)
    printtt("Готово! Проверьте viz/outputs/")
    printtt("=" * 50)

if __name__ == "__main__":
    main()
