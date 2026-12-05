"""Эволюция конфигурации: мутация гиперпараметров без новых данных."""
import random
import copy
from ..config import ModelConfig
from ..ml.recommender import Recommender

class Evolver:
    """(1+λ)-эволюция: мутируем конфиг, оставляем лучший по полезности."""

    def __init__(self, cfg: ModelConfig, lam: int = 4):
        self.best = copy.deepcopy(cfg)
        self.lam = lam
        self.best_score = self._score(self.best)

    def _score(self, cfg: ModelConfig) -> float:
        # полезность рекомендателя как фитнес (без внешних данных)
        r = Recommender(cfg).recommend()
        return r["utility"] - 0.1 * len(r["warnings"])

    def _mutate(self, cfg: ModelConfig) -> ModelConfig:
        c = copy.deepcopy(cfg)
        c.q *= random.uniform(0.5, 1.5)
        c.p_theta = min(1.0, max(0.0, c.p_theta + random.uniform(-0.1, 0.1)))
        c.eta = min(0.9999, max(0.9, c.eta + random.uniform(-0.01, 0.01)))
        return c

    def step(self) -> dict:
        improved = False
        for _ in range(self.lam):
            cand = self._mutate(self.best)
            s = self._score(cand)
            if s > self.best_score:
                self.best, self.best_score = cand, s
                improved = True
        return {"improved": improved, "score": self.best_score,
                "cfg": self.best.__dict__}
