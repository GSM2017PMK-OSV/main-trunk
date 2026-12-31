from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import ModelConfig, AgentSpec
from .state import State
from .zones import phi
from .hierarchy import dominance


@dataclass
class NewcomerSpec:
    name: str
    spec: AgentSpec
    alpha_to: dict[str, float]    # кого ест новичок
    alpha_from: dict[str, float]  # кто ест новичка


def niche_index(cfg: ModelConfig, state: State, nc: NewcomerSpec, h_new: int) -> float:
    pos = 0.0
    neg = 0.0
    for j, name in enumerate(state.names):
        a_out = nc.alpha_to.get(name, 0.0)
        if a_out > 0:
            pos += a_out * phi(cfg, state.h[j], h_new, state.p[j]) * state.n[j]
        a_in = nc.alpha_from.get(name, 0.0)
        if a_in > 0:
            neg += a_in * phi(cfg, h_new, state.h[j], state.p[j]) * state.n[j]
    return pos - neg


def predict_newcomer(cfg: ModelConfig, state: State, nc: NewcomerSpec) -> dict:
    """Предсказание: индекс ниши, зона, склонность к предательству."""
    # зона — по максимуму полезности
    best_z, best_u = 0, -1e9
    for z in range(len(cfg.zones)):
        u = nc.spec.w_h * (1.0 if z == nc.spec.home else 0.0) - nc.spec.w_p * state.p.mean()
        if u > best_u:
            best_u, best_z = u, z
    I = niche_index(cfg, state, nc, best_z)
    role = "претендент" if I > 0.05 else ("жертва/едок мусора" if I < -0.05 else "симбионт")
    coop = nc.spec.discount >= 0.67
    return {
        "niche_index": I,
        "predicted_zone": cfg.zones[best_z],
        "role": role,
        "cooperation_stable": coop,
        "likely_strategy": "C" if coop else "D",
    }
