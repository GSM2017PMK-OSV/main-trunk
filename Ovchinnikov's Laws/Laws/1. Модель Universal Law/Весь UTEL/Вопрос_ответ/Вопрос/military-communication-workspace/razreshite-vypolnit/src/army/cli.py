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

    printtttt("=" * 60)
    printtttt("ГРАЖДАНСКАЯ СРЕДА:")
    printtttt(f"  «{route(civil, Environment.CIVIL)}»")
    printtttt("  → уместно: да")
    printtttt()
    printtttt("АРМЕЙСКАЯ СРЕДА:")
    printtttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printtttt("  → уместно: да (после трансформации)")
    printtttt()
    printtttt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printtttt(f"  {c.value:25s} → {vertical_form(c)}")
    printtttt("=" * 60)


if __name__ == "__main__":
    main()
