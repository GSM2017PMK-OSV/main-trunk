"""DEFCON: уровни правовой защиты (1–5)."""
from enum import IntEnum
from dataclasses import dataclass, field

class DEFCON(IntEnum):
    FIVE = 5   # мирное время: только аудит
    FOUR = 4   # повышенная: водяные знаки + проверка лицензий
    THREE = 3  # кризис: обоюдное согласие обязательно
    TWO = 2    # конфликт: блокировка без подписи Ed25519
    ONE = 1    # война: полная блокировка + крипто-аудит

@dataclass
class DefconState:
    level: DEFCON = DEFCON.FIVE
    triggers: list = field(default_factory=list)
    actions: list = field(default_factory=list)

class DefconManager:
    """Управление уровнем правовой защиты."""

    def __init__(self):
        self.state = DefconState()

    def escalate(self, reason: str, to: DEFCON | None = None) -> DEFCON:
        if to is not None:
            self.state.level = to
        elif self.state.level > DEFCON.ONE:
            self.state.level = DEFCON(self.state.level - 1)
        self.state.triggers.append(reason)
        self.state.actions.append(self._action())
        return self.state.level

    def deescalate(self, to: DEFCON | None = None) -> DEFCON:
        if to is not None:
            self.state.level = to
        elif self.state.level < DEFCON.FIVE:
            self.state.level = DEFCON(self.state.level + 1)
        return self.state.level

    def _action(self) -> str:
        actions = {
            DEFCON.FIVE: "аудит",
            DEFCON.FOUR: "водяные знаки + проверка лицензий",
            DEFCON.THREE: "обоюдное согласие обязательно",
            DEFCON.TWO: "блокировка без Ed25519-подписи",
            DEFCON.ONE: "полная блокировка + крипто-аудит",
        }
        return actions[self.state.level]

    def require(self, has_license: bool, has_consent: bool,
                has_signature: bool) -> bool:
        lvl = self.state.level
        if lvl == DEFCON.FIVE:
            return True
        if lvl == DEFCON.FOUR:
            return has_license
        if lvl == DEFCON.THREE:
            return has_license and has_consent
        if lvl == DEFCON.TWO:
            return has_license and has_consent and has_signature
        return False  # DEFCON.ONE
