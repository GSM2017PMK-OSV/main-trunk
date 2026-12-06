"""Признаки иероглифа: s, u, R, F, M."""
from dataclasses import dataclass
import numpy as np

S_MAX = 48
U_MAX = 4

@dataclass
class Char:
    char: str
    S: int          # штрихи (проверять по двум словарям)
    K: int          # компоненты с повторами
    U: int          # уникальные компоненты
    F: float = 0.0  # частотность 0..1
    M: float = 0.5  # образность 0..1

    def __post_init__(self):
        if self.S <= 0 or self.K <= 0 or not (1 <= self.U <= self.K):
            raise ValueError("Нужно S>0, K>0 и 1<=U<=K")
        if not (0 <= self.F <= 1 and 0 <= self.M <= 1):
            raise ValueError("F и M должны быть в [0, 1]")

def features(c: Char, s_max: float = S_MAX, u_max: float = U_MAX) -> np.ndarray:
    """Вектор (s, u, 1-F, 1-M, R)."""
    return np.array([c.S / s_max, c.U / u_max, 1 - c.F, 1 - c.M, 1 - c.U / c.K])
