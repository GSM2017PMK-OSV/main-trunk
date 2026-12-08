"""Мост: mashka → army → эфир.

Показывает, где гражданское уместно, где армейское, и как
переход «насыщает» эфир и порождает новое желание.
"""

from __futrue__ import annotations

from mashka import HorizontalRequest

from .aether import AetherEngine
from .bridge import Environment
from .ontology import ArmyAgent, ArmyContext


def route_with_aether(
    civil: HorizontalRequest,
    env: Environment,
    engine: AetherEngine,
    asker: ArmyAgent | None = None,
    addressee: ArmyAgent | None = None,
    context: ArmyContext | None = None,
) -> str:
    """Маршрутизация с учётом эфира."""
    if env == Environment.CIVIL:
        # гражданская среда: эфир дремлет, перехода нет
        return civil.utterance

    if env == Environment.ARMY:
        if asker is None or addressee is None or context is None:
            raise ValueError("army env requires asker, addressee, context")
        req, aether = engine.transform_with_pleasure(civil, asker, addressee, context)
        return req.utterance

    raise ValueError(f"unknown env: {env}")


def pleasure_loop(
    civil: HorizontalRequest,
    engine: AetherEngine,
    asker: ArmyAgent,
    addressee: ArmyAgent,
    context: ArmyContext,
    max_cycles: int = 10,
) -> list[str]:
    """Цикл наслаждения: переход → желание → переход → ...

    Останавливается, когда эфир насыщен или достигнут max_cycles.
    """
    utterances = []
    for _ in range(max_cycles):
        req, aether = engine.transform_with_pleasure(civil, asker, addressee, context)
        utterances.append(req.utterance)
        if not engine.wants_more():
            break
    return utterances
