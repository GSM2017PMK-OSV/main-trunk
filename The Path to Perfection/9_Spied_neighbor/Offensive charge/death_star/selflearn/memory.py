"""Опыт: replay buffer для обучения на своих ошибках."""
import random
from dataclasses import dataclass, field
from collections import deque

@dataclass
class Experience:
    features: list[float]     # [n, q, g, p_theta, V, L]
    action: int               # 0=DJ, 1=Shor, 2=смешанная
    reward: float             # полезность
    predicted: int            # что модель предсказала
    correct: int              # что было оптимально
    error: float              # |reward_pred - reward_true|

@dataclass
class ExperienceMemory:
    capacity: int = 10_000
    buf: deque = field(default_factory=lambda: deque(maxlen=10_000))

    def __post_init__(self):
        self.buf = deque(maxlen=self.capacity)

    def add(self, e: Experience) -> None:
        self.buf.append(e)

    def sample(self, k: int) -> list[Experience]:
        if not self.buf:
            return []
        k = min(k, len(self.buf))
        return random.sample(list(self.buf), k)

    def hard_examples(self, k: int = 32) -> list[Experience]:
        """Самые ошибочные примеры — учиться на них в первую очередь."""
        return sorted(self.buf, key=lambda e: e.error, reverse=True)[:k]

    def __len__(self) -> int:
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
