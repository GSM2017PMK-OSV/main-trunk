"""Демонстрация работы модели."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cucumber_model import CucumberModel, ModelParams
from cucumber_model.visualize import demo_plots


def main():
    params = ModelParams(m0=0.15, n_agents=2)
    model = CucumberModel(params)
    sol = model.solve()
    print("=== Решение ===")
    print(f"Доли:        {sol.shares}")
    print(f"t промывки:  {sol.t_wash:.3f} с")
    print(f"Загрязнение: {sol.c_after:.3f}")
    print(f"Масса ост.:  {sol.mass_remaining:.4f} кг")
    print(f"Энергия:     {sol.energy_total:.1f} Дж")
    print(f"Энтропия:    {sol.entropy_total:.4f} Дж/К")
    print(f"Овцы целы:   {sol.sheep_safe}")
    files = demo_plots(model)
    print("Графики:", files)


if __name__ == "__main__":
    main()
