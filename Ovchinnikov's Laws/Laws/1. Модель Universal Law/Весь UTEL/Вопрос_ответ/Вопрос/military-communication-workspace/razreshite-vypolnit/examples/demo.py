"""Демонстрация трансформации: mashka → army."""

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

    printtt("=" * 60)
    printtt("ШАГ 1. Гражданский репозиторий (mashka):")
    printtt(f"  «{route(civil, Environment.CIVIL)}»")

    printtt("\nШАГ 2. Мост (bridge):")
    printtt("  mashka.HorizontalRequest → army.transform")

    printtt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printtt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printtt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printtt(f"  Запрос: {r.request.utterance}")
    printtt(f"  Ответ:  {r.answer.value}")
    printtt(f"  Успех:  {r.success}")

    printtt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printtt(f"  {c.value:25s} → {vertical_form(c)}")
    printtt("=" * 60)


if __name__ == "__main__":
    main()
