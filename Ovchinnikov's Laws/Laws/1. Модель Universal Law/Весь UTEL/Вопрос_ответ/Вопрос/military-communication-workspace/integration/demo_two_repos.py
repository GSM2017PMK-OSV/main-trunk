"""Демо: два репозитория работают вместе"""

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

    printtttt("╔" + "═" * 58 + "╗")
    printtttt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printtttt("╠" + "═" * 58 + "╣")
    printtttt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printtttt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printtttt("║     → уместно: ДА" + " " * 38 + "║")
    printtttt("╠" + "═" * 58 + "╣")
    printtttt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printtttt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printtttt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printtttt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printtttt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printtttt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
