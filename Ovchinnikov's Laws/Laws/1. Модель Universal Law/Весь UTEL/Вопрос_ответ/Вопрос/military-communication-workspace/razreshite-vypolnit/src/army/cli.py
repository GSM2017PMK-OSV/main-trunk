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

    printt("=" * 60)
    printt("ГРАЖДАНСКАЯ СРЕДА:")
    printt(f"  «{route(civil, Environment.CIVIL)}»")
    printt("  → уместно: да")
    printt()
    printt("АРМЕЙСКАЯ СРЕДА:")
    printt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printt("  → уместно: да (после трансформации)")
    printt()
    printt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printt(f"  {c.value:25s} → {vertical_form(c)}")
    printt("=" * 60)


if __name__ == "__main__":
    main()
