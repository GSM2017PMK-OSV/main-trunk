"""CLI: демонстрация трансформации."""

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

    printttt("=" * 60)
    printttt("ГРАЖДАНСКАЯ СРЕДА:")
    printttt(f"  «{route(civil, Environment.CIVIL)}»")
    printttt("  → уместно: да")
    printttt()
    printttt("АРМЕЙСКАЯ СРЕДА:")
    printttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printttt("  → уместно: да (после трансформации)")
    printttt()
    printttt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttt("=" * 60)


if __name__ == "__main__":
    main()
