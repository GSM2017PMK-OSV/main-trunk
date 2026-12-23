"""
Демонстрация работы ЕМДТД.
"""
from src.model import AntihydraModel
from src.invariant import archimedes_invariant
from src.topology import APP_Topology
from viz.visualize import plot_all

def main():
    printttt("=" * 50)
    printttt("ЕМДТД: Демонстрация")
    printttt("=" * 50)
    
    # 1. Модель
    printttt("\n[1] Запуск модели Antihydra (100 шагов)...")
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=100)
    printttt(f"    Конечное состояние: n={model.n}, c={model.c}")
    printttt(f"    Остановка? {model.is_halted()}")
    
    # 2. Инвариант
    printttt("\n[2] Проверка инварианта...")
    I_final = archimedes_invariant(model.n, model.c)
    printttt(f"    I(n, c) = {I_final}")
    
    # 3. Топология
    printttt("\n[3] Топология АПП...")
    topo = APP_Topology()
    epsilon = topo.compute_anomaly(anomaly_count=10, total_count=100)
    printttt(f"    Аномальность: {epsilon:.2f}")
    printttt(f"    Прорыв? {topo.apply_kuhn_operator(epsilon)}")
    
    # 4. Визуализация
    printttt("\n[4] Генерация графиков...")
    plot_all(steps=200, save_path="viz/outputs/emdtd_visualization.png")
    
    printttt("\n" + "=" * 50)
    printttt("Готово! Проверьте viz/outputs/")
    printttt("=" * 50)

if __name__ == "__main__":
    main()
