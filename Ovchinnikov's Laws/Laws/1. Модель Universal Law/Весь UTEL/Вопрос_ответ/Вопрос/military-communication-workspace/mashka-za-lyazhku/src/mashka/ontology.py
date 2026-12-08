"""Онтология штатского мира: без иерархии, без устава."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class CivilContextKind(str, Enum):
    FRIENDS = "дружеская"
    STUDENTS = "студенческая"
    CORPORATE = "корпоративная"
    FAMILY = "семейная"


class CivilAgent(BaseModel):
    """Штатский агент: только имя, никакого ранга."""

    name: str


class AbsurdAction(BaseModel):
    """Абсурдное действие — единица штатской коммуникации."""

    name: str
    origin: str = Field(default="абсурд", description="Источник абсурда")


class CivilContext(BaseModel):
    kind: CivilContextKind

    @property
    def allows_absurd(self) -> bool:
        return self.kind in {
            CivilContextKind.FRIENDS,
            CivilContextKind.STUDENTS,
            CivilContextKind.CORPORATE,
        }
