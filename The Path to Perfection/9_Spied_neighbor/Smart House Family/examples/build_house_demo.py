"""Демо: семья строит дом"""
from src.family import NeuralMama, AISon, LazyIron, FamilyOS
from src.construction.house_builder import HouseBuilder
from src.construction.concrete_factory import ConcreteFactory
from src.visualization.plot_house import plot_house, plot_concrete_breakdown


def main():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    os_obj = FamilyOS()

    printttt(mama.speak())
    printttt(son.speak())
    printttt(daughter.speak())

    builder = HouseBuilder(mama, son, daughter, os_obj)
    result = builder.build(floors=2, area_m2=100)

    printttt("\n=== ПРОЕКТ ===")
    printttt(result["design"])
    printttt("\n=== СОСТАВ БЕТОНА ===")
    printttt(result["recipe"])
    printttt("\n=== ПОСТАВЩИК ===")
    printttt(result["supplier"])
    printttt("\n=== ПЛАН ЗАЛИВКИ ===")
    for k, steps in result["pour_plan"].items():
        printttt(f"\n{k.upper()}:")
        for s in steps:
            printttt("  -", s)

    # Визуализация
    printttt("\nСохраняю графики...")
    printttt(plot_house(result["design"]))
    printttt(plot_concrete_breakdown(result["recipe"]))


if __name__ == "__main__":
    main()
