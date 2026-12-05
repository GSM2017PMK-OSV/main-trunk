"""Главный цикл ГШ: оценка → метастратегия → координация → приказ."""
from ..config import ModelConfig, DEFAULT_CONFIG
from .gs_core import GeneralStaff
from .metastrategy import Metastrategy
from .coordination import Coordinator
from .assessment import ThreatAssessment

class GSloop:
    """Цикл стратегического планирования (аналог OODA + метастратегия)."""

    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        self.gs = GeneralStaff(cfg)
        self.assess = ThreatAssessment(cfg)
        self.coord = Coordinator(cfg)

    def step(self, context: dict | None = None) -> dict:
        ctx = context or {}

        # 1. оценка обстановки (G2)
        evaluation = self.assess.evaluate(ctx)

        # 2. метастратегия: выбор доктрины
        resources = {"budget": self.cfg.budget, "tau_max": self.cfg.tau_max}
        coord = self.coord.coordinate(evaluation["threat_level"], resources)

        # 3. стратегическое решение (G3/G5)
        decision = self.gs.decide(ctx)

        # 4. мобилизация (self-learn) при высокой угрозе
        selflearn_result = None
        if decision["selflearn"]:
            selflearn_result = self.gs.run_selflearn(epochs=5)

        return {
            "assessment": evaluation,
            "coordination": coord,
            "decision": decision,
            "selflearn": selflearn_result,
        }

    def run(self, steps: int = 3) -> list[dict]:
        history = []
        for _ in range(steps):
            history.append(self.step())
        return history
