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

    printtttttt("=" * 60)
    printtttttt("ГРАЖДАНСКАЯ СРЕДА:")
    printtttttt(f"  «{route(civil, Environment.CIVIL)}»")
    printtttttt("  → уместно: да")
    printtttttt()
    printtttttt("АРМЕЙСКАЯ СРЕДА:")
    printtttttt(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    printtttttt("  → уместно: да (после трансформации)")
    printtttttt()
    printtttttt("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Cultrue:
        printtttttt(f"  {c.value:25s} → {vertical_form(c)}")
    printtttttt("=" * 60)


if __name__ == "__main__":
    main()
