"""Метрики качества модели."""
import numpy as np
from .memory import Episode


def reward(ep: Episode) -> float:
    """Награда: полезность минус штрафы."""
    penalty = 0.0
    if not ep.sheep_safe:
        penalty += 10.0                 # овца обижена — большой штраф
    if sum(ep.shares) > 1.0 + 1e-6:
        penalty += 5.0                  # нарушение сохранения
    if ep.c_after > 1.0 + 1e-6:
        penalty += 3.0                  # грязно
    fairness = 1.0 - np.std(ep.shares)  # равномерность
    return ep.objective + fairness - penalty


def rolling_reward(episodes, window: int = 10) -> float:
    if not episodes:
        return 0.0
    return float(np.mean([e.reward for e in episodes[-window:]]))


def trend(episodes, window: int = 10) -> float:
    """Производная награды: >0 — улучшаемся."""
    if len(episodes) < 2 * window:
        return 0.0
    old = np.mean([e.reward for e in episodes[-2*window:-window]])
    new = np.mean([e.reward for e in episodes[-window:]])
    return float(new - old)
