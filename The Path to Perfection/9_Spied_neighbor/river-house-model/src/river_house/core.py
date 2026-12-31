from __future__ import annotations
import numpy as np
from .config import ModelConfig
from .state import State
from .zones import phi, psi


def derivatives(cfg: ModelConfig, state: State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = len(state.names)
    dn = np.zeros(k)
    de = np.zeros(k)
    dp = np.zeros(k)

    for i, name in enumerate(state.names):
        spec = cfg.agents[name]
        growth = spec.r * state.n[i] * (1.0 - state.n[i] / spec.K)

        predation_loss = 0.0
        for j, pred in enumerate(state.names):
            if j == i:
                continue
            a = cfg.alpha.get((name, pred), 0.0)
            if a > 0:
                predation_loss += a * phi(cfg, state.h[i], state.h[j], state.p[j]) * state.n[i] * state.n[j]

        support_gain = 0.0
        for j, src in enumerate(state.names):
            b = cfg.beta.get((name, src), 0.0)
            if b > 0:
                support_gain += b * psi(cfg, state.h[i], state.h[j]) * state.n[i] * state.n[j]

        dn[i] = growth - predation_loss + support_gain

        gain_e = 0.0
        loss_e = 0.0
        for j, src in enumerate(state.names):
            b = cfg.beta.get((name, src), 0.0)
            if b > 0:
                gain_e += b * psi(cfg, state.h[i], state.h[j]) * state.n[j]
            a = cfg.alpha.get((name, src), 0.0)
            if a > 0:
                loss_e += a * phi(cfg, state.h[i], state.h[j], state.p[j]) * state.n[j]
        de[i] = spec.gamma * gain_e - spec.delta * state.e[i] - spec.lam * loss_e

        threat = 0.0
        for j, pred in enumerate(state.names):
            a = cfg.alpha.get((name, pred), 0.0)
            if a > 0:
                threat += a * phi(cfg, state.h[i], state.h[j], state.p[j]) * state.n[j]
        dp[i] = spec.mu * (threat - state.p[i]) - spec.nu * state.p[i]

    return dn, de, dp
