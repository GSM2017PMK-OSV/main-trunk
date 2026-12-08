"""Армейская онтология: агент с рангом, уставной контекст."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ArmyAgent(BaseModel):
    name: str
    rank: int = Field(ge=1, description="1=рядовой, ...")

    def __lt__(self, other: ArmyAgent) -> bool:
        return self.rank < other.rank

    def __le__(self, other: ArmyAgent) -> bool:
        return self.rank <= other.rank

    def __gt__(self, other: ArmyAgent) -> bool:
        return self.rank > other.rank


class ArmyContext(BaseModel):
    """Уставной контекст — всегда вертикальный."""

    ustav_active: bool = True

    @property
    def is_vertical(self) -> bool:
        return self.ustav_active
