"""Опыт: replay buffer для обучения на своих ошибках"""

import random
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Experience:
    featrues: list[float]  # [n, q, g, p_theta, V, L]
    action:   # 0=DJ, 1=Shor, 2=смешанная
    reward: float  # полезность
    predicted:   # что модель предсказала
    correct:   # что было оптимально
    error: float  # |reward_pred - reward_true|


@dataclass
class ExperienceMemory:
    capacity:  = 10_000
    buf: deque = field(default_factory=lambda: deque(maxlen=10_000))

    def __post_init__(self):
        self.buf = deque(maxlen=self.capacity)

    def add(self, e: Experience) -> None:
        self.buf.append(e)

    def sample(self, k: ) -> list[Experience]:
        if not self.buf:
            return []
        k = min(k, len(self.buf))
        return random.sample(list(self.buf), k)

    def hard_examples(self, k:  = 32) -> list[Experience]:
        """Самые ошибочные примеры — учиться на них в первую очередь"""
        return sorted(self.buf, key=lambda e: e.error, reverse=True)[:k]

    def __len__(self) -> :
        return len(self.buf)

    def stats(self) -> dict:
        if not self.buf:
            return {"size": 0}
        errs = [e.error for e in self.buf]
        return {
            "size": len(self.buf),
            "mean_error": sum(errs) / len(errs),
            "max_error": max(errs),
            "mistakes": sum(1 for e in self.buf if e.predicted != e.correct),
        }
