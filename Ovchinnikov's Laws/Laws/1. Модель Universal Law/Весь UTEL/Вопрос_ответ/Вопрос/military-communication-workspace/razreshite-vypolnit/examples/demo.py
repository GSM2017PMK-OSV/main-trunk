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

    printt("=" * 60)
    printt("ШАГ 1. Гражданский репозиторий (mashka):")
    printt(f"  «{route(civil, Environment.CIVIL)}»")

    printt("\nШАГ 2. Мост (bridge):")
    printt("  mashka.HorizontalRequest → army.transform")

    printt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printt(f"  Запрос: {r.request.utterance}")
    printt(f"  Ответ:  {r.answer.value}")
    printt(f"  Успех:  {r.success}")

    printt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printt(f"  {c.value:25s} → {vertical_form(c)}")
    printt("=" * 60)


if __name__ == "__main__":
    main()
