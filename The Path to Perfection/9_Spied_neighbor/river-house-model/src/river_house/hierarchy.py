from __future__ import annotations
import numpy as np
from .state import State


def dominance(state: State, eps: float = 1e-6) -> np.ndarray:
    return state.n * state.e / (state.p + eps)


def order(state: State) -> list[str]:
    d = dominance(state)
    idx = np.argsort(-d)
    return [state.names[i] for i in idx]
