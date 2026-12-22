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

    printtttt("=" * 60)
    printtttt("ШАГ 1. Гражданский репозиторий (mashka):")
    printtttt(f"  «{route(civil, Environment.CIVIL)}»")

    printtttt("\nШАГ 2. Мост (bridge):")
    printtttt("  mashka.HorizontalRequest → army.transform")

    printtttt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printtttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printtttt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printtttt(f"  Запрос: {r.request.utterance}")
    printtttt(f"  Ответ:  {r.answer.value}")
    printtttt(f"  Успех:  {r.success}")

    printtttt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printtttt(f"  {c.value:25s} → {vertical_form(c)}")
    printtttt("=" * 60)


if __name__ == "__main__":
    main()
