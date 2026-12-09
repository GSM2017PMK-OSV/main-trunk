"""Демонстрация элемента «Эфир»: переход как наслаждение."""

from army import ArmyAgent, ArmyContext
from army.aether import AetherEngine, simulate_nymphomania
from army.aether_bridge import pleasure_loop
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

    printtt("╔" + "═" * 62 + "╗")
    printtt("║  🜀 ЭЛЕМЕНТ «ЭФИР» (Ae): НИМФОМАНИЯ ПЕРЕХОДА" + " " * 17 + "║")
    printtt("╠" + "═" * 62 + "╣")

    engine = AetherEngine()
    utterances = pleasure_loop(civil, engine, private, sergeant, ctx, max_cycles=6)

    for i, u in enumerate(utterances, 1):
        printtt(f"║  Цикл {i}: «{u[:45]:45s}…» ║")
        printtt(
            f"║     excitation={engine.excitation:.2f}  "
            f"craving={engine.craving:.2f}  "
            f"state={engine.state.value:12s} ║"
        )

    printtt("╠" + "═" * 62 + "╣")
    printtt(f"║  Эфир хочет ещё: {engine.wants_more()}" + " " * 40 + "║")
    printtt("╚" + "═" * 62 + "╝")

    printtt("\nТраектория нимфомании:")
    traj = simulate_nymphomania(n_cycles=8)
    for i, a in enumerate(traj):
        printtt(f"  {i:2d}: state={a.state.value:12s} " f"exc={a.excitation:.2f} craving={a.craving:.2f}")


if __name__ == "__main__":
    main()
