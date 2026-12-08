"""CLI: демонстрация трансформации."""

from __future__ import annotations

from mashka import AbsurdAction, CivilAgent, CivilContext, HorizontalRequest

from .bridge import Environment, route
from .culture import Culture, vertical_form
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

    print("=" * 60)
    print("ГРАЖДАНСКАЯ СРЕДА:")
    print(f"  «{route(civil, Environment.CIVIL)}»")
    print("  → уместно: да")
    print()
    print("АРМЕЙСКАЯ СРЕДА:")
    print(f"  «{route(civil, Environment.ARMY, private, sergeant, ctx)}»")
    print("  → уместно: да (после трансформации)")
    print()
    print("КУЛЬТУРНЫЕ ФОРМЫ:")
    for c in Culture:
        print(f"  {c.value:25s} → {vertical_form(c)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
