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

    printttttt("=" * 60)
    printttttt("ШАГ 1. Гражданский репозиторий (mashka):")
    printttttt(f"  «{route(civil, Environment.CIVIL)}»")

    printttttt("\nШАГ 2. Мост (bridge):")
    printttttt("  mashka.HorizontalRequest → army.transform")

    printttttt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printttttt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printttttt(f"  Запрос: {r.request.utterance}")
    printttttt(f"  Ответ:  {r.answer.value}")
    printttttt(f"  Успех:  {r.success}")

    printttttt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttttt("=" * 60)


if __name__ == "__main__":
    main()
