"""Метастратегия: стратегия над стратегиями.

По определению: метастратегия — это «стратегия для реализации стратегии»
или «план планов», который выбирает между конкурирующими подстратегиями
и задаёт концептуальные рамки до начала детального планирования [citation:1][citation:9].
"""
from dataclasses import dataclass
from ..config import ModelConfig
from ..core.game import GameModel

@dataclass
class Metastrategy:
    """Высший уровень: определяет *как* выбирать стратегии.

    Уровни:
    - метастратегия: какие стратегии вообще рассматривать
    - стратегия: конкретный выбор (DJ / Shor / смешанная)
    - тактика: параметры (T, eps, batch)
    """

    cfg: ModelConfig
    doctrine: str = "adaptive"   # adaptive / blitz / siege

    def select_doctrine(self, threat_level: str, resources: dict) -> str:
        """Выбор доктрины по уровню угрозы и ресурсам."""
        if threat_level == "war" and resources.get("budget", 1e6) > 1e5:
            self.doctrine = "siege"     # осада (Шор + QFT)
        elif threat_level in ("calm", "tense"):
            self.doctrine = "blitz"     # блицкриг (DJ)
        else:
            self.doctrine = "adaptive"  # смешанная
        return self.doctrine

    def allowed_strategies(self) -> list[str]:
        """Какие стратегии разрешены доктриной."""
        if self.doctrine == "blitz":
            return ["DJ (блицкриг)"]
        if self.doctrine == "siege":
            return ["Shor (осада+QFT)"]
        return ["DJ (блицкриг)", "Shor (осада+QFT)", "смешанная"]

    def frame(self, threat_level: str) -> dict:
        """Концептуальные рамки для планирования."""
        return {
            "doctrine": self.doctrine,
            "allowed": self.allowed_strategies(),
            "threat": threat_level,
            "principle": "экономия сил" if self.doctrine == "blitz" else "гарантия поражения",
        }
