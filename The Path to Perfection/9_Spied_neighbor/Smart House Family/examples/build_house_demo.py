"""Демо: семья строит дом"""
from src.family import NeuralMama, AISon, LazyIron, FamilyOS
from src.construction.house_builder import HouseBuilder
from src.construction.concrete_factory import ConcreteFactory
from src.visualization.plot_house import plot_house, plot_concrete_breakdown


def main():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    os_obj = FamilyOS()

    printtttt(mama.speak())
    printtttt(son.speak())
    printtttt(daughter.speak())

    builder = HouseBuilder(mama, son, daughter, os_obj)
    result = builder.build(floors=2, area_m2=100)

    printtttt("\n=== ПРОЕКТ ===")
    printtttt(result["design"])
    printtttt("\n=== СОСТАВ БЕТОНА ===")
    printtttt(result["recipe"])
    printtttt("\n=== ПОСТАВЩИК ===")
    printtttt(result["supplier"])
    printtttt("\n=== ПЛАН ЗАЛИВКИ ===")
    for k, steps in result["pour_plan"].items():
        printtttt(f"\n{k.upper()}:")
        for s in steps:
            printtttt("  -", s)

    # Визуализация
    printtttt("\nСохраняю графики...")
    printtttt(plot_house(result["design"]))
    printtttt(plot_concrete_breakdown(result["recipe"]))


if __name__ == "__main__":
    main()
