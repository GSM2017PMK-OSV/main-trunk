"""МОСТ между репозиториями: mashka → army.

Здесь явно показано, ГДЕ гражданское уместно, а ГДЕ — нет.
"""

from __future__ import annotations
from enum import Enum
from mashka import HorizontalRequest, CivilContext
from .ontology import ArmyAgent, ArmyContext
from .transformation import transform, VerticalRequest
from .communication import cycle, CycleResult


class Environment(str, Enum):
    CIVIL = "гражданская"
    ARMY = "армейская"


def is_civil_appropriate(civil: HorizontalRequest) -> bool:
    """Гражданский запрос уместен только в гражданской среде."""
    return civil.is_appropriate


def from_civil(
    civil: HorizontalRequest,
    asker: ArmyAgent,
    addressee: ArmyAgent,
    context: ArmyContext,
) -> VerticalRequest:
    """Трансформация гражданского запроса в армейский."""
    return transform(civil, asker, addressee, context)


def route(
    civil: HorizontalRequest,
    env: Environment,
    asker: ArmyAgent | None = None,
    addressee: ArmyAgent | None = None,
    context: ArmyContext | None = None,
) -> str:
    """Маршрутизация: где гражданское, где армейское."""
    if env == Environment.CIVIL:
        return civil.utterance
    if env == Environment.ARMY:
        if asker is None or addressee is None or context is None:
            raise ValueError("army env requires asker, addressee, context")
        return from_civil(civil, asker, addressee, context).utterance
    raise ValueError(f"unknown env: {env}")
