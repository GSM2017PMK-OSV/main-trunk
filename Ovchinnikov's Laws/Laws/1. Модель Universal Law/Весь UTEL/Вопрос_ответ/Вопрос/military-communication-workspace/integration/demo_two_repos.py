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

    printtttttt("╔" + "═" * 58 + "╗")
    printtttttt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printtttttt("╠" + "═" * 58 + "╣")
    printtttttt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printtttttt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printtttttt("║     → уместно: ДА" + " " * 38 + "║")
    printtttttt("╠" + "═" * 58 + "╣")
    printtttttt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printtttttt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printtttttt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printtttttt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printtttttt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printtttttt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
