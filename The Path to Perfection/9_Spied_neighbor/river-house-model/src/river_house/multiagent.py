from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from .config import ModelConfig, AgentSpec
from .state import State
from .newcomer import NewcomerSpec, predict_newcomer
from .hierarchy import dominance


@dataclass
class LLMAgent:
    name: str
    spec: AgentSpec
    policy: Callable[[dict], int]  # возвращает стратегию 0=C, 1=D


@dataclass
class MultiAgentConfig:
    base: ModelConfig
    agents: dict[str, LLMAgent] = field(default_factory=dict)
    steps: int = 100
    seed: int = 0


def _observation(cfg: ModelConfig, state: State, name: str) -> dict:
    i = state.names.index(name)
    dom = dominance(state)
    threat = float(sum(
        cfg.alpha.get((name, other), 0.0) * state.n[j]
        for j, other in enumerate(state.names) if j != i
    ))
    return {
        "name": name,
        "n": float(state.n[i]),
        "e": float(state.e[i]),
        "p": float(state.p[i]),
        "zone": cfg.zones[int(state.h[i])],
        "dominance": float(dom[i]),
        "threat": threat,
        "order": sorted(state.names, key=lambda nm: -dom[state.names.index(nm)]),
    }


def rule_policy(obs: dict) -> int:
    """Правило для LLM-заглушки: предавать при высоком страхе/угрозе."""
    if obs["p"] > 0.6 or obs["threat"] > 0.5:
        return 1
    return 0


def run_multiagent(mac: MultiAgentConfig) -> dict:
    cfg = mac.base
    rng = np.random.default_rng(mac.seed)
    np.random.seed(mac.seed)

    names = list(cfg.agents.keys())
    state = State.zeros(names)
    for i, name in enumerate(names):
        state.h[i] = cfg.agents[name].home

    history = {"t": [], "n": [], "p": [], "strategy": []}
    for step in range(mac.steps):
        # 1) каждый LLM-агент наблюдает и выбирает стратегию
        for i, name in enumerate(names):
            obs = _observation(cfg, state, name)
            agent = mac.agents.get(name)
            if agent is not None:
                state.strategy[i] = agent.policy(obs)

        # 2) детерминированный шаг ядра
        from .core import derivatives
        from .zones import choose_zones
        choose_zones(cfg, state)
        dn, de, dp = derivatives(cfg, state)
        state.n = np.clip(state.n + cfg.dt * dn, 1e-3, None)
        state.e = np.clip(state.e + cfg.dt * de, 0.0, 1.0)
        state.p = np.clip(state.p + cfg.dt * dp, 0.0, 1.0)

        history["t"].append(step * cfg.dt)
        history["n"].append(state.n.copy())
        history["p"].append(state.p.copy())
        history["strategy"].append(state.strategy.copy())

    return {"final_state": state, "history": history}


def default_agents(cfg: ModelConfig) -> dict[str, LLMAgent]:
    return {
        name: LLMAgent(name=name, spec=spec, policy=rule_policy)
        for name, spec in cfg.agents.items()
    }
