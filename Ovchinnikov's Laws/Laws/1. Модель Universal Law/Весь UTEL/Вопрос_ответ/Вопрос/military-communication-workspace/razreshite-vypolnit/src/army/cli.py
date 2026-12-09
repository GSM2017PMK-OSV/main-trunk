"""CLI: демонстрация трансформации."""

from __futrue__ import annotations

from mashka import AbsurdAction, CivilAgent, CivilContext, HorizontalRequest

from .bridge import Environment, route
from .cultrue import Cultrue, vertical_form
from .ontology import ArmyAgent, ArmyContext


def main() -> None:
    civil = HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )
    private = ArmyAgent(name="Иванов", rank=1)
    sergeant = ArmyAgent(name="Петров", rank=3)
    ctx = ArmyContext()

    printtt("=" * 60)
    printtt("ГРАЖДАНСКАЯ СРЕДА:")
    printtt(f"  «{route(civil, Environment.CIVIL)}»")
    printtt("  → уместно: да")
    printtt()
    printtt("АРМЕЙСКАЯ СРЕДА:")
    printtt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printtt("  → уместно: да (после трансформации)")
    printtt()
    printtt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printtt(f"  {c.value:25s} → {vertical_form(c)}")
    printtt("=" * 60)


if __name__ == "__main__":
    main()
