"""Ядро безопасности: эшелонированный контур защиты ГШ.

Уровни (эшелоны):
1. Периметр (ПВО/ПРО) — высокоточные удары, ракеты, дроны
2. Контрразведка (СМЕРШ) — диверсанты, шпионы, внутренние угрозы
3. QRF — быстрое реагирование на прорыв
4. Снайперская защита — дальние точечные угрозы
5. Целостность модели — отравление данных, backdoor, adversarial
6. Криптозащита — каналы связи, API
"""
from dataclasses import dataclass, field
from enum import Enum

class ThreatType(str, Enum):
    MISSILE = "высокоточный удар"
    DRONE = "дрон"
    SABOTEUR = "диверсант"
    SNIPER = "снайпер"
    INSIDER = "внутренний"
    POISONING = "отравление данных"
    ADVERSARIAL = "adversarial-атака"
    API_ATTACK = "атака на API"
    EXFILTRATION = "утечка"

class ThreatLevel(str, Enum):
    LOW = "низкий"
    MEDIUM = "средний"
    HIGH = "высокий"
    CRITICAL = "критический"

@dataclass
class SecurityState:
    level: ThreatLevel = ThreatLevel.LOW
    shields: float = 1.0          # 0..1 (целостность контура)
    alerts: list = field(default_factory=list)
    blocked: int = 0
    detected: int = 0
    neutralized: int = 0

class SecurityCore:
    """Командный центр безопасности ГШ."""

    def __init__(self):
        self.state = SecurityState()
        self.layers = {
            "perimeter": None,
            "counterintel": None,
            "qrf": None,
            "sniper": None,
            "integrity": None,
        }

    def register(self, name: str, layer):
        self.layers[name] = layer

    def threat_level(self, threats: list[ThreatType]) -> ThreatLevel:
        critical = {ThreatType.MISSILE, ThreatType.INSIDER,
                    ThreatType.POISONING, ThreatType.EXFILTRATION}
        high = {ThreatType.SABOTEUR, ThreatType.SNIPER,
                ThreatType.ADVERSARIAL, ThreatType.API_ATTACK}
        if any(t in critical for t in threats):
            return ThreatLevel.CRITICAL
        if any(t in high for t in threats):
            return ThreatLevel.HIGH
        if threats:
            return ThreatLevel.MEDIUM
        return ThreatLevel.LOW

    def respond(self, threats: list[ThreatType]) -> dict:
        """Эшелонированный ответ на угрозы."""
        level = self.threat_level(threats)
        self.state.level = level
        results = {}

        for t in threats:
            if t in (ThreatType.MISSILE, ThreatType.DRONE):
                if self.layers["perimeter"]:
                    results[t.value] = self.layers["perimeter"].intercept(t)
            elif t in (ThreatType.SABOTEUR, ThreatType.INSIDER):
                if self.layers["counterintel"]:
                    results[t.value] = self.layers["counterintel"].detect(t)
                if self.layers["qrf"]:
                    results[t.value + "_qrf"] = self.layers["qrf"].neutralize(t)
            elif t == ThreatType.SNIPER:
                if self.layers["sniper"]:
                    results[t.value] = self.layers["sniper"].counter_snipe()
            elif t in (ThreatType.POISONING, ThreatType.ADVERSARIAL):
                if self.layers["integrity"]:
                    results[t.value] = self.layers["integrity"].check(t)

        # обновляем щит
        blocked = sum(1 for r in results.values() if r.get("blocked"))
        self.state.blocked += blocked
        self.state.detected += len(results)
        self.state.shields = max(0.0, 1.0 - 0.1 * (len(threats) - blocked))
        return {"level": level.value, "results": results,
                "shields": self.state.shields}
