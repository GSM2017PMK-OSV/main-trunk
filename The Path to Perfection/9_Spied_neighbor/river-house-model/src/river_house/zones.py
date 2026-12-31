from __future__ import annotations
import numpy as np
from .config import ModelConfig
from .state import State


def zone_distance(cfg: ModelConfig, h_i: int, h_j: int) -> float:
    return abs(cfg.zone_positions[h_i] - cfg.zone_positions[h_j])


def phi(cfg: ModelConfig, h_i: int, h_j: int, p_j: float) -> float:
    """Доступность жертвы i для хищника j."""
    d = zone_distance(cfg, h_i, h_j)
    return float(np.exp(-d * d / (2 * cfg.sigma ** 2)) * (1.0 - p_j))


def psi(cfg: ModelConfig, h_i: int, h_j: int) -> float:
    d = zone_distance(cfg, h_i, h_j)
    return float(np.exp(-d * d / (2 * cfg.sigma ** 2)))


def choose_zones(cfg: ModelConfig, state: State) -> None:
    """Softmax-выбор зоны по полезности (in-place)."""
    k = len(state.names)
    for i, name in enumerate(state.names):
        spec = cfg.agents[name]
        util = np.zeros(len(cfg.zones))
        for z in range(len(cfg.zones)):
            competition = 0.0
            for j, other in enumerate(state.names):
                if j == i:
                    continue
                competition += cfg.alpha.get((name, other), 0.0) * state.n[j] * phi(cfg, z, state.h[j], state.p[j])
            util[z] = (
                spec.w_e * state.e[i]
                - spec.w_p * state.p[i]
                - spec.w_c * competition
                + spec.w_h * (1.0 if z == spec.home else 0.0)
            )
        z_prob = np.exp(spec.eta * (util - util.max()))
        z_prob /= z_prob.sum()
        state.h[i] = int(np.random.choice(len(cfg.zones), p=z_prob))
