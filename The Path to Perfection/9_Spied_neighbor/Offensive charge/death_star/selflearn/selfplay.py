"""Самогенерация задач: модель сама создаёт себе вызовы."""

import random

from ..config import ModelConfig
from ..core.game import GameModel


class SelfPlay:
    """Генерирует конфигурации, где модель чаще всего ошибается."""

    def __init__(self, memory=None):
        self.memory = memory

    def generate(self, k: int = 16, focus_hard: bool = True) -> list[ModelConfig]:
        cfgs = []
        # 1. трудные примеры из памяти
        if focus_hard and self.memory and len(self.memory):
            for e in self.memory.hard_examples(k // 2):
                n, q, g, p_theta, V, L = e.features
                cfgs.append(ModelConfig(n=int(n), q=float(q), p_theta=float(p_theta), V=float(V), L=float(L)))
        # 2. случайные + пограничные p_theta (около порога)
        while len(cfgs) < k:
            n = random.randint(2, 12)
            q = 10 ** random.uniform(-5, -2)
            p_theta = random.choice(
                [
                    random.random(),
                    random.uniform(0.4, 0.6),  # около порога
                    0.99,
                    0.01,
                ]
            )
            cfgs.append(ModelConfig(n=n, q=q, p_theta=p_theta))
        return cfgs

    def label(self, cfg: ModelConfig) -> tuple[int, float]:
        """Оптимальное действие и его полезность (учитель = игра)."""
        res = GameModel(cfg).decide()
        if "DJ" in res.strategy:
            a = 0
        elif "Shor" in res.strategy:
            a = 1
        else:
            a = 2
        return a, res.utility
