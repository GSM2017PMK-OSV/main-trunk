"""Демо: два репозитория работают вместе."""

from army import ArmyAgent, ArmyContext, cycle
from army.bridge import Environment, route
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

    print("╔" + "═" * 58 + "╗")
    print("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    print("╠" + "═" * 58 + "╣")
    print("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    print(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    print("║     → уместно: ДА" + " " * 38 + "║")
    print("╠" + "═" * 58 + "╣")
    print("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    print(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    print("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    print("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    print(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    print("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
