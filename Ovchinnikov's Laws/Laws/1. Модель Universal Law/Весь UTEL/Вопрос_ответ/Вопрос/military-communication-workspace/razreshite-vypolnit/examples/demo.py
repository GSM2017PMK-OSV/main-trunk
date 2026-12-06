"""Демонстрация трансформации: mashka → army."""

from mashka import CivilAgent, AbsurdAction, CivilContext, HorizontalRequest
from army import ArmyAgent, ArmyContext, cycle
from army.bridge import route, Environment
from army.culture import Culture, vertical_form


def main():
    civil = HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )
    private = ArmyAgent(name="Иванов", rank=1)
    sergeant = ArmyAgent(name="Петров", rank=3)
    ctx = ArmyContext()

    print("=" * 60)
    print("ШАГ 1. Гражданский репозиторий (mashka):")
    print(f"  «{route(civil, Environment.CIVIL)}»")

    print("\nШАГ 2. Мост (bridge):")
    print("  mashka.HorizontalRequest → army.transform")

    print("\nШАГ 3. Армейский репозиторий (razreshite):")
    print(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")

    print("\nШАГ 4. Полный цикл:")
    r = cycle(civil, private, sergeant, ctx)
    print(f"  Запрос: {r.request.utterance}")
    print(f"  Ответ:  {r.answer.value}")
    print(f"  Успех:  {r.success}")

    print("\nШАГ 5. Культуры:")
    for c in Culture:
        print(f"  {c.value:25s} → {vertical_form(c)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
