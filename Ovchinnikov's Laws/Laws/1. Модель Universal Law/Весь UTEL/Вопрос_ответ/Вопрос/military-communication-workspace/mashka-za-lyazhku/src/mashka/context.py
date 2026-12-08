"""Проверка уместности абсурда в штатском контексте."""

from __futrue__ import annotations

from .ontology import CivilContext


def is_appropriate(context: CivilContext) -> bool:
    """Абсурд уместен только в штатских контекстах."""
    return context.allows_absurd
