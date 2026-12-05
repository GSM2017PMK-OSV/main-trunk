"""Конфигурация модели."""
from dataclasses import dataclass, field
from typing import Literal

@dataclass
class ModelConfig:
    # квантовые параметры
    n: int = 8                      # число кубитов
    q: float = 1e-3                 # ошибка на кубит
    gamma: float = 1.0              # константа шума
    c_min: float = 1e-3             # порог когерентности
    # стоимости
    c_h: float = 1.0
    c_u: float = 1.0
    c_q: float = 1.0
    budget: float = 1e6
    tau_max: float = 1e6
    # игра
    V: float = 100.0                # ценность победы
    L: float = 50.0                 # потери при провале
    p_theta: float = 0.5            # априорная P(сильный соперник)
    # надёжность
    eta: float = 0.999              # целевая вероятность успеха
    # штрафы
    lam_cost: float = 1.0
    lam_time: float = 1.0
    lam_noise: float = 1.0

    def cost_dj(self) -> float:
        return self.c_h * self.n + self.c_u * self.n**3

    def cost_shor(self, T: int = 1) -> float:
        import math
        return T * (self.c_h * self.n + self.c_u * self.n**3
                    + self.c_q * self.n**2 * math.log2(self.n + 1)
                    * math.log2(math.log2(self.n + 2)))

DEFAULT_CONFIG = ModelConfig()
