"""LLM-агенты с fallback на rule-based."""
from ..config import ModelConfig, DEFAULT_CONFIG
from ..ml.recommender import Recommender
from ..ml.llm_client import LLMClient
from ..ml.prompts import (
    SCOUT_SYSTEM, SNIPER_SYSTEM, COMMANDER_SYSTEM, RECOMMENDER_SYSTEM,
)
from ..ml.agents import ScoutAgent, SniperAgent, CommanderAgent

class LLMScout:
    name = "Скорцени (LLM-разведка)"
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()
        self.fallback = ScoutAgent()

    def act(self, context: dict) -> str:
        prompt = (
            f"n={context.get('n')}, q={context.get('q')}, "
            f"strong_hint={context.get('strong')}, g={context.get('g')}"
        )
        return self.client.chat(SCOUT_SYSTEM, prompt)

class LLMSniper:
    name = "Снайпер (LLM-прицел)"
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()
        self.fallback = SniperAgent()

    def act(self, context: dict) -> str:
        prompt = (
            f"Соперник strong={context.get('strong')}, "
            f"q={context.get('q')}, g={context.get('g')}. "
            f"Выбери eps (0/1) и объясни."
        )
        return self.client.chat(SNIPER_SYSTEM, prompt)

class LLMCommander:
    name = "Командир (LLM-кулак)"
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG,
                 client: LLMClient | None = None):
        self.cfg = cfg
        self.client = client or LLMClient()
        self.rec = Recommender(cfg)
        self.fallback = CommanderAgent(cfg)

    def act(self, context: dict) -> str:
        r = self.rec.recommend(
            p0=context.get("p0", 0.4),
            g=context.get("g", 10),
        )
        payload = (
            f"Данные рекомендателя: {r}. "
            f"p_theta={self.cfg.p_theta}, V={self.cfg.V}, L={self.cfg.L}. "
            f"Выбери стратегию."
        )
        out = self.client.json_chat(COMMANDER_SYSTEM, payload)
        if "strategy" not in out:
            return self.fallback.act(context)
        return (f"[{self.name}] strategy={out.get('strategy')}, "
                f"eps={out.get('eps')}, T={out.get('T')}, "
                f"reason={out.get('reason','—')}")

def llm_recommend(cfg: ModelConfig = DEFAULT_CONFIG,
                  client: LLMClient | None = None) -> str:
    client = client or LLMClient()
    r = Recommender(cfg).recommend()
    return client.chat(RECOMMENDER_SYSTEM, f"Данные: {r}")
