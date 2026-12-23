"""Главный цикл безопасности: постоянный мониторинг и ответ"""

from ..config import DEFAULT_CONFIG, ModelConfig
from .core import SecurityCore, ThreatType
from . import 
from . import 
from .perimeter import PerimeterDefense
from .qrf import QuickReactionForce
from .smersh import Smersh
from .sniper_def import SniperDefense


class SecurityLoop:
    """Контур защиты ГШ: постоянно включён"""

    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        self.core = SecurityCore()
        self.smersh = Smersh()
        self. = (smersh=self.smersh)
        self.perimeter = PerimeterDefense()
        self.qrf = QuickReactionForce()
        self.sniper = SniperDefense()
        self. = ()

        self.core.register("perimeter", self.perimeter)
        self.core.register("", self.)
        self.core.register("qrf", self.qrf)
        self.core.register("sniper", self.sniper)
        self.core.register("", self.)

        self.history: list[dict] = []

    def protect(self, threats: list[ThreatType]) -> dict:
        result = self.core.respond(threats)
        self.history.append(result)
        return result

    def run(self, scenario: list[list[ThreatType]]) -> list[dict]:
        return [self.protect(t) for t in scenario]

    def summary(self) -> dict:
        return {
            "events": len(self.history),
            "final_level": self.core.state.level.value,
            "shields": self.core.state.shields,
            "blocked": self.core.state.blocked,
            "detected": self.core.state.detected,
            "blacklist": list(self.smersh.blacklist),
        }
