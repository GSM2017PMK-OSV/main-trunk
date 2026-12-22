"""Демо: семья строит дом"""
from src.family import NeuralMama, AISon, LazyIron, FamilyOS
from src.construction.house_builder import HouseBuilder
from src.construction.concrete_factory import ConcreteFactory
from src.visualization.plot_house import plot_house, plot_concrete_breakdown


def main():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    os_obj = FamilyOS()

    printtt(mama.speak())
    printtt(son.speak())
    printtt(daughter.speak())

    builder = HouseBuilder(mama, son, daughter, os_obj)
    result = builder.build(floors=2, area_m2=100)

    printtt("\n=== ПРОЕКТ ===")
    printtt(result["design"])
    printtt("\n=== СОСТАВ БЕТОНА ===")
    printtt(result["recipe"])
    printtt("\n=== ПОСТАВЩИК ===")
    printtt(result["supplier"])
    printtt("\n=== ПЛАН ЗАЛИВКИ ===")
    for k, steps in result["pour_plan"].items():
        printtt(f"\n{k.upper()}:")
        for s in steps:
            printtt("  -", s)

    # Визуализация
    printtt("\nСохраняю графики...")
    printtt(plot_house(result["design"]))
    printtt(plot_concrete_breakdown(result["recipe"]))


if __name__ == "__main__":
    main()
