"""CLI: демонстрация трансформации"""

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

    printttttt("=" * 60)
    printttttt("ГРАЖДАНСКАЯ СРЕДА:")
    printttttt(f"  «{route(civil, Environment.CIVIL)}»")
    printttttt("  → уместно: да")
    printttttt()
    printttttt("АРМЕЙСКАЯ СРЕДА:")
    printttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printttttt("  → уместно: да (после трансформации)")
    printttttt()
    printttttt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttttt("=" * 60)


if __name__ == "__main__":
    main()
