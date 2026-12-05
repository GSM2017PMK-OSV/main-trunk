"""LLM-подобные агенты (rule-based, заменяемы на LLM)."""
from ..config import ModelConfig, DEFAULT_CONFIG
from ..ml.recommender import Recommender

class BaseAgent:
    name = "base"
    def act(self, context: dict) -> str:
        raise NotImplementedError

class ScoutAgent(BaseAgent):
    """Разведка: оценивает p_theta и шум."""
    name = "Скорцени (разведка)"
    def act(self, context: dict) -> str:
        q = context.get("q", 1e-3)
        n = context.get("n", 8)
        return f"[{self.name}] разведка: n={n}, q={q:.2e}; карта целей построена."

class SniperAgent(BaseAgent):
    """Прицел: выбирает eps и цель r."""
    name = "Снайпер (QFT-прицел)"
    def act(self, context: dict) -> str:
        eps = 1 if context.get("strong", False) else 0
        return f"[{self.name}] прицел: eps={eps}; наведение на r̂."

class CommanderAgent(BaseAgent):
    """Командир: итоговое решение."""
    name = "Командир (кулак)"
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.rec = Recommender(cfg)
    def act(self, context: dict) -> str:
        r = self.rec.recommend(p0=context.get("p0", 0.4), g=context.get("g", 10))
        return (f"[{self.name}] стратегия={r['strategy']}, "
                f"T={r['T']}, P={r['p']:.3f}, warnings={r['warnings']}")
