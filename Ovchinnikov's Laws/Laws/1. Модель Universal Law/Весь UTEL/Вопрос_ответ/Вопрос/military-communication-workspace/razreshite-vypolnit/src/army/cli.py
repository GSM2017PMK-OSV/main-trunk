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

    printttttttt("=" * 60)
    printttttttt("ГРАЖДАНСКАЯ СРЕДА:")
    printttttttt(f"  «{route(civil, Environment.CIVIL)}»")
    printttttttt("  → уместно: да")
    printttttttt()
    printttttttt("АРМЕЙСКАЯ СРЕДА:")
    printttttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printttttttt("  → уместно: да (после трансформации)")
    printttttttt()
    printttttttt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printttttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printttttttt("=" * 60)


if __name__ == "__main__":
    main()
