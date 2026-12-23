"""Демонстрация элемента «Эфир»: переход как наслаждение"""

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

    printttttttt("╔" + "═" * 62 + "╗")
    printttttttt("║  🜀 ЭЛЕМЕНТ «ЭФИР» (Ae): НИМФОМАНИЯ ПЕРЕХОДА" + " " * 17 + "║")
    printttttttt("╠" + "═" * 62 + "╣")

    engine = AetherEngine()
    utterances = pleasure_loop(civil, engine, private, sergeant, ctx, max_cycles=6)

    for i, u in enumerate(utterances, 1):
        printttttttt(f"║  Цикл {i}: «{u[:45]:45s}…» ║")
        printttttttt(
            f"║     excitation={engine.excitation:.2f}  "
            f"craving={engine.craving:.2f}  "
            f"state={engine.state.value:12s} ║"
        )

    printttttttt("╠" + "═" * 62 + "╣")
    printttttttt(f"║  Эфир хочет ещё: {engine.wants_more()}" + " " * 40 + "║")
    printttttttt("╚" + "═" * 62 + "╝")

    printttttttt("\nТраектория нимфомании:")
    traj = simulate_nymphomania(n_cycles=8)
    for i, a in enumerate(traj):
        printttttttt(f"  {i:2d}: state={a.state.value:12s} " f"exc={a.excitation:.2f} craving={a.craving:.2f}")


if __name__ == "__main__":
    main()
