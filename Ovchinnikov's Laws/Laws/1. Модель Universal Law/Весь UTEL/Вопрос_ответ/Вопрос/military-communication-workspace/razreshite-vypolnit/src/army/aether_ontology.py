"""Онтология элемента «Эфир» (Aether).

В первых изданиях таблицы Менделеева эфир мыслился как «всемирная среда»,
«пятый элемент» (квинтэссенция), носитель света и взаимодействий.
Здесь — метафора: эфир есть СРЕДА ПЕРЕХОДА, которая при каждом акте
трансформации «насыщается» и требует нового акта.

Терминология намеренно метафорична и не является буквальной.
"""

from __future__ import annotations
from enum import Enum
from pydantic import BaseModel, Field


class AetherState(str, Enum):
    """Состояния эфира в процессе перехода."""
    DORMANT = "дремлющий"        # эфир не активен
    AROUSED = "возбуждённый"     # переход начат
    PEAK = "пиковый"             # момент трансформации
    SATIATED = "насыщенный"      # после акта
    CRAVING = "жаждущий"         # требует нового акта


class Aether(BaseModel):
    """Элемент «Эфир»: среда перехода с памятью и влечением."""
    symbol: str = "Ae"
    atomic_number: int = 0        # в первых изданиях эфир шёл «нулевым»
    state: AetherState = AetherState.DORMANT
    excitation: float = Field(ge=0.0, le=1.0, default=0.0)
    cycles_completed: int = Field(ge=0, default=0)
    craving: float = Field(ge=0.0, le=1.0, default=0.0)

    @property
    def is_satiated(self) -> bool:
        return self.state == AetherState.SATIATED

    @property
    def wants_more(self) -> bool:
        """Нимфомания перехода: насыщение порождает новое желание."""
        return self.craving >= 0.5
