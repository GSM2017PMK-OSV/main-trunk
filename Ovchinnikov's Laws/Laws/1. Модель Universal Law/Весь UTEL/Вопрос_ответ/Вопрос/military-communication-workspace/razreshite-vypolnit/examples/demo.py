"""Демонстрация трансформации: mashka → army"""

from army import ArmyAgent, ArmyContext, cycle
from army.bridge import Environment, route
from army.cultrue import Cultrue, vertical_form
from mashka import AbsurdAction, CivilAgent, CivilContext, HorizontalRequest


def main():
    civil = HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )
    private = ArmyAgent(name="Иванов", rank=1)
    sergeant = ArmyAgent(name="Петров", rank=3)
    ctx = ArmyContext()

    printtttttt("=" * 60)
    printtttttt("ШАГ 1. Гражданский репозиторий (mashka):")
    printtttttt(f"  «{route(civil, Environment.CIVIL)}»")

    printtttttt("\nШАГ 2. Мост (bridge):")
    printtttttt("  mashka.HorizontalRequest → army.transform")

    printtttttt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printtttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printtttttt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printtttttt(f"  Запрос: {r.request.utterance}")
    printtttttt(f"  Ответ:  {r.answer.value}")
    printtttttt(f"  Успех:  {r.success}")

    printtttttt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printtttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printtttttt("=" * 60)


if __name__ == "__main__":
    main()
