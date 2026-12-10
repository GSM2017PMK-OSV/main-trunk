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

    printttt("=" * 60)
    printttt("ШАГ 1. Гражданский репозиторий (mashka):")
    printttt(f"  «{route(civil, Environment.CIVIL)}»")

    printttt("\nШАГ 2. Мост (bridge):")
    printttt("  mashka.HorizontalRequest → army.transform")

    printttt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printttt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printttt(f"  Запрос: {r.request.utterance}")
    printttt(f"  Ответ:  {r.answer.value}")
    printttt(f"  Успех:  {r.success}")

    printttt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttt("=" * 60)


if __name__ == "__main__":
    main()
