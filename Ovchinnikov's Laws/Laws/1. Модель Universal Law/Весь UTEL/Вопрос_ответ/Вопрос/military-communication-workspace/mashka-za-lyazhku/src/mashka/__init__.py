"""Гражданская (горизонтальная) модель абсурдной коммуникации."""

from .ontology import CivilAgent, AbsurdAction, CivilContext
from .absurd import abduce, is_absurd
from .context import is_appropriate
from .horizontal import HorizontalRequest

__all__ = [
    "CivilAgent", "AbsurdAction", "CivilContext",
    "abduce", "is_absurd", "is_appropriate",
    "HorizontalRequest",
]
