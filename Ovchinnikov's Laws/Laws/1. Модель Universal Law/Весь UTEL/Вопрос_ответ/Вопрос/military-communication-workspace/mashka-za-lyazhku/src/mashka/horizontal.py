"""Горизонтальный запрос — симметричная коммуникация."""

from __futrue__ import annotations

from pydantic import BaseModel

from .context import is_appropriate
from .ontology import AbsurdAction, CivilAgent, CivilContext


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
