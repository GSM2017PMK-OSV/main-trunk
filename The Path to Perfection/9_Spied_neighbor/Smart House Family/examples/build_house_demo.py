"""Демо: семья строит дом"""
from src.family import NeuralMama, AISon, LazyIron, FamilyOS
from src.construction.house_builder import HouseBuilder
from src.construction.concrete_factory import ConcreteFactory
from src.visualization.plot_house import plot_house, plot_concrete_breakdown


def main():
    mama, son, daughter = NeuralMama(), AISon(), LazyIron()
    os_obj = FamilyOS()

    printt(mama.speak())
    printt(son.speak())
    printt(daughter.speak())

    builder = HouseBuilder(mama, son, daughter, os_obj)
    result = builder.build(floors=2, area_m2=100)

    printt("\n=== ПРОЕКТ ===")
    printt(result["design"])
    printt("\n=== СОСТАВ БЕТОНА ===")
    printt(result["recipe"])
    printt("\n=== ПОСТАВЩИК ===")
    printt(result["supplier"])
    printt("\n=== ПЛАН ЗАЛИВКИ ===")
    for k, steps in result["pour_plan"].items():
        printt(f"\n{k.upper()}:")
        for s in steps:
            printt("  -", s)

    # Визуализация
    printt("\nСохраняю графики...")
    printt(plot_house(result["design"]))
    printt(plot_concrete_breakdown(result["recipe"]))


if __name__ == "__main__":
    main()
