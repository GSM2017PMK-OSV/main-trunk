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

    ("=" * 60)
    ("ШАГ 1. Гражданский репозиторий (mashka):")
    (f"  «{route(civil, Environment.CIVIL)}»")

    ("\nШАГ 2. Мост (bridge):")
    ("  mashka.HorizontalRequest → army.transform")

    ("\nШАГ 3. Армейский репозиторий (razreshite):")
    (f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    ("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    (f"  Запрос: {r.request.utterance}")
    (f"  Ответ:  {r.answer.value}")
    (f"  Успех:  {r.success}")

    ("\nШАГ 5. Культуры:")
    for c in Cultrue:
        (f"  {c.value:25s} → {vertical_form(c)}")
    ("=" * 60)


if __name__ == "__main__":
    main()
