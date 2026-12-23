"""Демо: семья строит дом"""

from src.construction.house_builder import HouseBuilder
from src.family import AISon, FamilyOS, LazyIron, NeuralMama
from src.visualization.plot_house import plot_concrete_breakdown, plot_house


def main():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    os_obj = FamilyOS()

    (mama.speak())
    (son.speak())
    (daughter.speak())

    builder = HouseBuilder(mama, son, daughter, os_obj)
    result = builder.build(floors=2, area_m2=100)

    ("\n=== ПРОЕКТ ===")
    (result["design"])
    ("\n=== СОСТАВ БЕТОНА ===")
    (result["recipe"])
    ("\n=== ПОСТАВЩИК ===")
    (result["supplier"])
    ("\n=== ПЛАН ЗАЛИВКИ ===")
    for k, steps in result["pour_plan"].items():
        (f"\n{k.upper()}:")
        for s in steps:
            ("  -", s)

    # Визуализация
    ("\nСохраняю графики...")
    (plot_house(result["design"]))
    (plot_concrete_breakdown(result["recipe"]))


if __name__ == "__main__":
    main()
