"""Адаптация весов агентов (градиентный подъём по награде)."""
from dataclasses import replace
import numpy as np
from .social import SocialAgent
from .memory import Episode


def adapt_agents(agents, episodes, lr: float = 0.05):
    """
    Простая политика обучения:
    - если овца обижена -> увеличиваем её delta (вес справедливости)
    - если загрязнение высокое -> увеличиваем gamma всем
    - если награда растёт -> слегка уменьшаем штрафы (exploit)
    """
    if not episodes:
        return agents
    last = episodes[-1]
    new_agents = []
    for a in agents:
        gamma = a.gamma + lr * (1.0 if last.c_after > 1.0 else -0.01)
        delta = a.delta + lr * (1.0 if not last.sheep_safe else -0.01)
        new_agents.append(replace(
            a,
            gamma=max(gamma, 0.01),
            delta=max(delta, 0.01),
        ))
    return new_agents
