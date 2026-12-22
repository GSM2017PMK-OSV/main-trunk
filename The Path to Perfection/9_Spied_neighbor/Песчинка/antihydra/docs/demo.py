"""
Демонстрация работы ЕМДТД.
"""
from src.model import AntihydraModel
from src.invariant import archimedes_invariant
from src.topology import APP_Topology
from viz.visualize import plot_all

def main():
    printt("=" * 50)
    printt("ЕМДТД: Демонстрация")
    printt("=" * 50)
    
    # 1. Модель
    printt("\n[1] Запуск модели Antihydra (100 шагов)...")
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    printt(f"    Конечное состояние: n={model.n}, c={model.c}")
    printt(f"    Остановка? {model.is_halted()}")
    
    # 2. Инвариант
    printt("\n[2] Проверка инварианта...")
    I_final = archimedes_invariant(model.n, model.c)
    printt(f"    I(n, c) = {I_final}")
    
    # 3. Топология
    printt("\n[3] Топология АПП...")
    topo = APP_Topology()
    epsilon = topo.compute_anomaly(anomaly_count=10, total_count=100)
    printt(f"    Аномальность: {epsilon:.2f}")
    printt(f"    Прорыв? {topo.apply_kuhn_operator(epsilon)}")
    
    # 4. Визуализация
    printt("\n[4] Генерация графиков...")
    plot_all(steps=200, save_path="viz/outputs/emdtd_visualization.png")
    
    printt("\n" + "=" * 50)
    printt("Готово! Проверьте viz/outputs/")
    printt("=" * 50)

if __name__ == "__main__":
    main()
