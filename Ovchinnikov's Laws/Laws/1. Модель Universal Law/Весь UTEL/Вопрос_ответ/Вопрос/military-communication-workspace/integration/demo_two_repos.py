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

    printttt("╔" + "═" * 58 + "╗")
    printttt("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    printttt("╠" + "═" * 58 + "╣")
    printttt("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    printttt(f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    printttt("║     → уместно: ДА" + " " * 38 + "║")
    printttt("╠" + "═" * 58 + "╣")
    printttt("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    printttt(f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    printttt("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    printttt("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    printttt(f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    printttt("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
