from __future__ import annotations
import numpy as np
from .config import ModelConfig
from .state import State


T, R, P, S = 3.0, 2.0, 0.0, -1.0  # выигрыши


def is_cooperation_stable(discount: float) -> bool:
    """Условие устойчивости кооперации в повторяющейся дилемме заключённого."""
    return discount >= (T - R) / (T - P)


def update_strategies(cfg: ModelConfig, state: State) -> None:
    """Простая эвристика: если кооперация устойчива — C, иначе D."""
    for i, name in enumerate(state.names):
        spec = cfg.agents[name]
        # страх повышает выгоду предательства
        eff_discount = spec.discount * (1.0 - 0.5 * state.p[i])
        state.strategy[i] = 0 if is_cooperation_stable(eff_discount) else 1


def strategy_modulates_alpha(cfg: ModelConfig, state: State, prey_i: int, pred_j: int) -> float:
    a = cfg.alpha.get((state.names[prey_i], state.names[pred_j]), 0.0)
    if state.strategy[pred_j] == 1:
        a *= 1.2
    return a
