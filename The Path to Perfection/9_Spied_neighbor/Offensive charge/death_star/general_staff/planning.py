"""Планирование: G-структура (G1–G9) по образцу генштабов [citation:3]."""
from dataclasses import dataclass, field
from ..config import ModelConfig

@dataclass
class PlanningCell:
    """Плановый отдел (G3/G5: операции + планы)."""

    cfg: ModelConfig

    def suggest_T(self, threat_level: str) -> int:
        """Рекомендуемое число повторов по уровню угрозы."""
        base = {"calm": 3, "tense": 5, "crisis": 10, "conflict": 20, "war": 30}
        return base.get(threat_level, 10)

    def suggest_eps(self, threat_level: str) -> int:
        """Прицел: нужен ли QFT."""
        return 1 if threat_level in ("conflict", "war") else 0

    def g_structure(self) -> dict:
        """Функциональная структура ГШ (аналог G1–G9)."""
        return {
            "G1": "персонал (LLM-агенты)",
            "G2": "разведка (ThreatAssessment)",
            "G3": "операции (BlitzkriegModel.run)",
            "G4": "логистика (Cost/Budget)",
            "G5": "планы (PlanningCell)",
            "G6": "связь (API/Coordination)",
            "G7": "обучение (SelfLearnLoop)",
            "G8": "финансы (Cost/Utility)",
            "G9": "гражданские связи (Recommender/Agents)",
        }
