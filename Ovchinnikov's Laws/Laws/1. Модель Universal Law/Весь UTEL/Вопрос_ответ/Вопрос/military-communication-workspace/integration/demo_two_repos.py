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

    ("╔" + "═" * 58 + "╗")
    ("║  ДВА РЕПОЗИТОРИЯ: mashka ↔ razreshite" + " " * 20 + "║")
    ("╠" + "═" * 58 + "╣")
    ("║  🏛️  ГРАЖДАНСКАЯ СРЕДА:" + " " * 33 + "║")
    (f"║     «{route(civil, Environment.CIVIL)}»" + " " * 22 + "║")
    ("║     → уместно: ДА" + " " * 38 + "║")
    ("╠" + "═" * 58 + "╣")
    ("║  🎖️  АРМЕЙСКАЯ СРЕДА:" + " " * 36 + "║")
    (f"║     «{route(civil, Environment.ARMY, private, sergeant, ctx)}»" + " " * 10 + "║")
    ("║     → уместно: ДА (после трансформации)" + " " * 17 + "║")
    ("╠" + "═" * 58 + "╣")
    r = cycle(civil, private, sergeant, ctx)
    (f"║  Ответ: {r.answer.value:20s} Успех: {r.success}" + " " * 15 + "║")
    ("╚" + "═" * 58 + "╝")


if __name__ == "__main__":
    main()
