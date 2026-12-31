from __future__ import annotations
import numpy as np
from .config import ModelConfig
from .state import State


def stochastic_step(cfg: ModelConfig, state: State, rng: np.random.Generator, dt: float) -> np.ndarray:
    """Ито-шум для страха: chi * p * (1-p) * dW."""
    k = len(state.names)
    dp_noise = np.zeros(k)
    for i, name in enumerate(state.names):
        spec = cfg.agents[name]
        if spec.chi > 0:
            dW = rng.normal(0.0, np.sqrt(dt))
            dp_noise[i] = spec.chi * state.p[i] * (1.0 - state.p[i]) * dW
    return dp_noise
