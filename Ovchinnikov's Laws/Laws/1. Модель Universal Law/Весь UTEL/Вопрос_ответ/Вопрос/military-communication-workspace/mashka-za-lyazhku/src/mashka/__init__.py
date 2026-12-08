"""Гражданская (горизонтальная) модель абсурдной коммуникации."""

from .absurd import abduce, is_absurd
from .context import is_appropriate
from .horizontal import HorizontalRequest
from .ontology import AbsurdAction, CivilAgent, CivilContext

__all__ = [
    "CivilAgent",
    "AbsurdAction",
    "CivilContext",
    "abduce",
    "is_absurd",
    "is_appropriate",
    "HorizontalRequest",
]
