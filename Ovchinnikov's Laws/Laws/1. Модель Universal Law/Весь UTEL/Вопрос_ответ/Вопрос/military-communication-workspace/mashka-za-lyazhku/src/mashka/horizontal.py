"""Горизонтальный запрос — симметричная коммуникация."""

from __future__ import annotations
from pydantic import BaseModel
from .ontology import CivilAgent, AbsurdAction, CivilContext
from .context import is_appropriate


class HorizontalRequest(BaseModel):
    agent: CivilAgent
    action: AbsurdAction
    context: CivilContext

    @property
    def utterance(self) -> str:
        return f"Можно {self.action.name}?"

    @property
    def is_appropriate(self) -> bool:
        return is_appropriate(self.context)

    @property
    def modality(self) -> str:
        """Штатское «можно» двойственно: деонтическое ИЛИ алатическое."""
        return "деонтическое ∨ алатическое"