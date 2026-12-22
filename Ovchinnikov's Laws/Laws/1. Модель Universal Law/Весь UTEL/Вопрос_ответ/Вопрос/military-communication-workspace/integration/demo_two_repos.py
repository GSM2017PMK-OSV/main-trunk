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

    printttttt("╔" + "═" * 58 + "╗")
    printttttt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printttttt("╠" + "═" * 58 + "╣")
    printttttt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printttttt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printttttt("║     → уместно: ДА" + " " * 38 + "║")
    printttttt("╠" + "═" * 58 + "╣")
    printttttt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printttttt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printttttt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printttttt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printttttt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printttttt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
