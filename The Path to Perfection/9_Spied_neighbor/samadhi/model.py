"""Модель сознания, способного достигать самадхи.

Формальная метафора:
- сознание = вектор внимания по множеству «объектов созерцания»;
- самадхи = состояние, при котором энтропия распределения внимания → 0,
  а «субъект» и «объект» перестают различаться.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Consciousness:
    """Сознание как распределение внимания по объектам созерцания."""

    n_objects: int = 5
    attention: np.ndarray = field(default=None)
    subject_self: float = 1.0  # степень «отдельности» наблюдателя (0..1)

    def __post_init__(self) -> None:
        if self.n_objects < 1:
            raise ValueError("n_objects must be >= 1")
        if self.attention is None:
            self.attention = np.ones(self.n_objects, dtype=float)
        self.attention = np.asarray(self.attention, dtype=float)
        if self.attention.shape != (self.n_objects,):
            raise ValueError("attention must have shape (n_objects,)")
        self._normalize()

    def _normalize(self) -> None:
        total = self.attention.sum()
        if total <= 0:
            raise ValueError("attention sum must be positive")
        self.attention = self.attention / total

    def entropy(self) -> float:
        """Энтропия распределения внимания (мера рассеянности)."""
        p = self.attention
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def max_entropy(self) -> float:
        """Максимальная энтропия (для n_objects == 1 равна 0)."""
        return float(np.log(self.n_objects)) if self.n_objects > 1 else 0.0

    def concentration(self) -> float:
        """Концентрация: 0 = рассеяно, 1 = вся энергия на одном объекте."""
        if self.n_objects == 1:
            return 1.0
        return 1.0 - self.entropy() / self.max_entropy()

    def step(
        self,
        focus: int,
        lr: float = 0.1,
        noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Один шаг медитации: усилить внимание к объекту `focus`."""
        if not (0 <= focus < self.n_objects):
            raise IndexError(f"focus must be in [0, {self.n_objects - 1}]")
        target = np.zeros(self.n_objects)
        target[focus] = 1.0
        self.attention = (1 - lr) * self.attention + lr * target
        if noise > 0:
            if rng is None:
                raise ValueError("rng required when noise > 0")
            self.attention += rng.normal(0, noise, size=self.n_objects)
            self.attention = np.clip(self.attention, 0, None)
        self.subject_self *= 1.0 - 0.5 * lr * self.concentration()
        self.subject_self = float(np.clip(self.subject_self, 0.0, 1.0))
        self._normalize()


class SamadhiModel:
    """Управляет процессом достижения самадхи."""

    def __init__(self, n_objects: int = 5, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)
        init = self._rng.random(n_objects) + 0.1
        self.consciousness = Consciousness(n_objects=n_objects, attention=init)
        self.history: List[dict] = []

    def meditate(
        self,
        steps: int = 200,
        focus: int = 0,
        lr: float = 0.08,
        noise: float = 0.0,
    ) -> List[dict]:
        """Выполнить `steps` шагов медитации на объект `focus`."""
        self.history = []
        for t in range(steps):
            self.consciousness.step(
                focus=focus, lr=lr, noise=noise, rng=self._rng
            )
            self.history.append(
                {
                    "step": t,
                    "concentration": self.consciousness.concentration(),
                    "subject_self": self.consciousness.subject_self,
                    "entropy": self.consciousness.entropy(),
                }
            )
        return self.history

    def reached_samadhi(self, threshold: float = 0.95) -> bool:
        """Достигнуто ли самадхи: концентрация выше порога и «я» растворено."""
        c = self.consciousness
        return c.concentration() >= threshold and c.subject_self <= 0.1
