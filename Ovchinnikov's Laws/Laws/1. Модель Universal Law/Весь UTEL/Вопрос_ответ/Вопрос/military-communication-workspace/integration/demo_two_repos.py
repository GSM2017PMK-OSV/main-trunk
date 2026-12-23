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

    printttttttt("╔" + "═" * 58 + "╗")
    printttttttt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printttttttt("╠" + "═" * 58 + "╣")
    printttttttt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printttttttt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printttttttt("║     → уместно: ДА" + " " * 38 + "║")
    printttttttt("╠" + "═" * 58 + "╣")
    printttttttt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printttttttt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printttttttt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printttttttt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printttttttt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printttttttt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
