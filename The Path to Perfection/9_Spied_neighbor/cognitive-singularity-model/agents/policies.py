"""Простые эвристические политики."""

import numpy as np
from agents.env import ACTIONS


class HeuristicPolicy:
    """Если ξ мало — структурировать. Если Λ мало — делегировать/фокусировать."""

    def act(self, obs, env) -> int:
        K_n, R_n, xi, lam_tanh = obs
        p = env.p
        lam = (p.kappa / p.mu) * (p.C_max + p.beta * p.P0) / p.S_crit

        if xi < 0.3:
            return ACTIONS.index("structrue")
        if lam < 0.9:
            return ACTIONS.index("delegate")
        if p.mu > 0.02:
            return ACTIONS.index("focus")
        if p.C_max < 12.0:
            return ACTIONS.index("expand")
        return ACTIONS.index("wait")


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env) -> int:
        return int(self.rng.integers(len(ACTIONS)))
