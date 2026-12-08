"""Оператор абсурдизации Δ (только в штатском мире)."""

from __futrue__ import annotations

from .ontology import AbsurdAction

_CATALOG = {
    "взять предмет": "Машку за ляжку",
    "нарушить порядок": "козу на воз",
    "сделать нечто": "Машку за ляжку и козу на возу",
}


def abduce(name: str) -> AbsurdAction:
    """Прямой оператор Δ: обычное действие → абсурдное."""
    return AbsurdAction(name=_CATALOG.get(name, name))


def is_absurd(action: AbsurdAction) -> bool:
    return action.name in _CATALOG.values()
