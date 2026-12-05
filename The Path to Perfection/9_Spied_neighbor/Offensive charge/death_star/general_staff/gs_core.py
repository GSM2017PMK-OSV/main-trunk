"""Генеральный штаб: мозг стратегического планирования.

Функции (по образцу реальных ГШ):
- стратегическое планирование (война/оборона) [citation:2]
- распределение ресурсов и приоритетов [citation:2]
- координация между уровнями (стратегия ↔ операция ↔ тактика) [citation:1]
- оценка угроз и рисков
- управление мобилизацией (self-learn как "мобилизация модели")
"""
from dataclasses import dataclass, field
from ..config import ModelConfig, DEFAULT_CONFIG
from ..core.game import GameModel
from ..selflearn.loop import SelfLearnLoop
from ..selflearn.evolve import Evolver
from ..security.security_loop import SecurityLoop

@dataclass
class GSState:
    """Текущее состояние ГШ."""
    cfg: ModelConfig
    strategy: str = "DJ"          # выбранная стратегия
    sigma: float = 0.0            # смешанная стратегия
    threat_level: str = "calm"    # calm/tense/crisis/conflict/war
    resources: dict = field(default_factory=dict)
    orders: list = field(default_factory=list)

class GeneralStaff:
    """Высший планирующий орган модели.

    Не выполняет операций сам — отдаёт приказы:
    - какую стратегию выбрать (ε)
    - сколько повторов (T)
    - когда запускать self-learn
    - какие конфиги эволюционировать
    """

    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        self.state = GSState(cfg=cfg)
        self.game = GameModel(cfg)
        self.planner = PlanningCell(cfg)
        self.security = SecurityLoop(cfg)

    def assess(self, context: dict | None = None) -> dict:
        """Оценка обстановки (G2: разведка + анализ)."""
        ctx = context or {}
        p_theta = ctx.get("p_theta", self.cfg.p_theta)
        q = ctx.get("q", self.cfg.q)
        g = ctx.get("g", 10)

        # уровень угрозы (по p_theta и шуму)
        if p_theta > 0.8 or q > 1e-2:
            threat = "war"
        elif p_theta > 0.6 or q > 1e-3:
            threat = "conflict"
        elif p_theta > 0.4:
            threat = "crisis"
        elif p_theta > 0.2:
            threat = "tense"
        else:
            threat = "calm"

        self.state.threat_level = threat
        return {"threat": threat, "p_theta": p_theta, "q": q, "g": g}

    def decide(self, context: dict | None = None) -> dict:
        """Стратегическое решение (G3/G5: операции + планы)."""
        assessment = self.assess(context)
        decision = self.game.decide()

        # приказ
        order = {
            "strategy": decision.strategy,
            "sigma": decision.sigma_star,
            "threat": assessment["threat"],
            "eps": 0 if "DJ" in decision.strategy else 1,
            "T": self.planner.suggest_T(assessment["threat"]),
            "selflearn": assessment["threat"] in ("conflict", "war"),
        }
        self.state.orders.append(order)
        self.state.strategy = decision.strategy
        self.state.sigma = decision.sigma_star
        return order

    def run_selflearn(self, epochs: int = 10) -> dict:
        """Мобилизация модели (self-learn как обучение войск)."""
        loop = SelfLearnLoop(self.cfg, epochs=epochs, batch=8)
        loop.run()
        return loop.summary()

    def evolve_config(self, steps: int = 5) -> dict:
        """Эволюция конфигурации (модернизация вооружений)."""
        evo = Evolver(self.cfg)
        for _ in range(steps):
            evo.step()
        self.cfg = evo.best
        return {"best_cfg": evo.best.__dict__, "score": evo.best_score}
