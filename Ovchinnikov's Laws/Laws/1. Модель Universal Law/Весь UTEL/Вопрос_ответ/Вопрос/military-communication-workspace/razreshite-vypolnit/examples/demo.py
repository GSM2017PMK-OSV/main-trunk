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

    printttttttt("=" * 60)
    printttttttt("ШАГ 1. Гражданский репозиторий (mashka):")
    printttttttt(f"  «{route(civil, Environment.CIVIL)}»")

    printttttttt("\nШАГ 2. Мост (bridge):")
    printttttttt("  mashka.HorizontalRequest → army.transform")

    printttttttt("\nШАГ 3. Армейский репозиторий (razreshite):")
    printttttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    printttttttt("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    printttttttt(f"  Запрос: {r.request.utterance}")
    printttttttt(f"  Ответ:  {r.answer.value}")
    printttttttt(f"  Успех:  {r.success}")

    printttttttt("\nШАГ 5. Культуры:")
    for c in Cultrue:
        printttttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttttttt("=" * 60)


if __name__ == "__main__":
    main()
