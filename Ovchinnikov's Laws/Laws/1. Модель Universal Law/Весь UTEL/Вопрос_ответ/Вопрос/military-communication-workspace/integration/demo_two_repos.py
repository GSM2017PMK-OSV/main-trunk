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

    printtt("╔" + "═" * 58 + "╗")
    printtt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printtt("╠" + "═" * 58 + "╣")
    printtt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printtt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printtt("║     → уместно: ДА" + " " * 38 + "║")
    printtt("╠" + "═" * 58 + "╣")
    printtt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printtt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printtt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printtt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printtt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printtt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
