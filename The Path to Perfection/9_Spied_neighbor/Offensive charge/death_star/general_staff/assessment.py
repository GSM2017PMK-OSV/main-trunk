"""Оценка угроз и рисков (G2: разведка)."""

from dataclasses import dataclass

from ..config import ModelConfig


@dataclass
class ThreatAssessment:
    """Оценка обстановки: угроза, риск, готовность."""

    cfg: ModelConfig

    def evaluate(self, context: dict) -> dict:
        p_theta = context.get("p_theta", self.cfg.p_theta)
        q = context.get("q", self.cfg.q)
        g = context.get("g", 10)

        # риск декогеренции
        from ..core.noise import g_max

        gm = g_max(1.0, self.cfg.c_min, self.cfg.n, q)
        decoherence_risk = "high" if g > gm else "low"

        # риск перерасхода
        from ..core.model import BlitzkriegModel

        cost = BlitzkriegModel(self.cfg).cost(eps=1, T=10)
        budget_risk = "high" if cost > self.cfg.budget else "low"

        # уровень угрозы
        if p_theta > 0.8:
            level = "war"
        elif p_theta > 0.6:
            level = "conflict"
        elif p_theta > 0.4:
            level = "crisis"
        elif p_theta > 0.2:
            level = "tense"
        else:
            level = "calm"

        return {
            "threat_level": level,
            "decoherence_risk": decoherence_risk,
            "budget_risk": budget_risk,
            "g_max": gm,
            "recommendation": self._recommend(level, decoherence_risk, budget_risk),
        }

    def _recommend(self, level: str, dec: str, bud: str) -> str:
        if dec == "high":
            return "снизить n или q перед атакой"
        if bud == "high":
            return "снизить T или использовать DJ"
        if level in ("conflict", "war"):
            return "Шор + QFT + self-learn"
        return "DJ (блицкриг)"
