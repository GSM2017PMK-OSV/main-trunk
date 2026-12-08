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

    printt("╔" + "═" * 58 + "╗")
    printt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printt("╠" + "═" * 58 + "╣")
    printt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printt("║     → уместно: ДА" + " " * 38 + "║")
    printt("╠" + "═" * 58 + "╣")
    printt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
