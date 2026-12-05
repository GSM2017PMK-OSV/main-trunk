"""Координация уровней: стратегия ↔ операция ↔ тактика.

По метастратегии: согласование действий на всех уровнях,
преодоление противоречий между стейкхолдерами [citation:1].
"""
from ..config import ModelConfig
from .metastrategy import Metastrategy
from .planning import PlanningCell

class Coordinator:
    """Связующее звено между метастратегией, стратегией и тактикой."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.meta = Metastrategy(cfg)
        self.plan = PlanningCell(cfg)

    def coordinate(self, threat_level: str, resources: dict) -> dict:
        """Согласовать уровни."""
        doctrine = self.meta.select_doctrine(threat_level, resources)
        frame = self.meta.frame(threat_level)
        T = self.plan.suggest_T(threat_level)
        eps = self.plan.suggest_eps(threat_level)

        # проверка согласованности
        consistent = (
            (doctrine == "blitz" and eps == 0) or
            (doctrine == "siege" and eps == 1) or
            (doctrine == "adaptive")
        )

        return {
            "doctrine": doctrine,
            "frame": frame,
            "T": T,
            "eps": eps,
            "consistent": consistent,
            "warning": None if consistent else "доктрина и прицел рассогласованы",
        }
