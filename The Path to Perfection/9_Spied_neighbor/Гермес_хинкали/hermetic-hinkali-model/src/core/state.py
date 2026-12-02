"""Пространство состояний системы (раздел 1 модели)."""
from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


@dataclass
class SystemState:
    """Полное состояние: (psi, x, lambda, omega, p, Phi, m)."""
    # Физические переменные хинкали
    m_t: float = 40.0        # масса теста, г
    m_f: float = 40.0        # масса начинки, г
    m_o: float = 200.0       # масса лука, г
    V_w: float = 100.0       # вода в начинке, мл
    r: float = 6.0           # радиус, см
    h: float = 2.0           # толщина, мм
    n_s: int = 20            # число складок
    T_cook: float = 9.0      # время варки, мин

    # Информационное состояние
    psi: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))

    # Спектр (условно)
    omega: float = 1.0
    # Полярность
    p: float = 0.0

    def to_vector(self) -> np.ndarray:
        return np.array([self.m_t, self.m_f, self.m_o, self.V_w,
                         self.r, self.h, self.n_s, self.T_cook])

    def lambda_invariants(self) -> Dict[str, float]:
        return {
            "lambda1_flour_water": 500 / 250,
            "lambda2_meat_onion": (300 + 300) / self.m_o,
            "lambda3_dough_filling": self.m_t / self.m_f,
            "lambda4_thickness_radius": (self.h / 10) / self.r,
        }

    def polarity(self, beta: float = 4.0, w0: float = 0.1) -> float:
        w = self.V_w / self.m_f
        return float(np.tanh(beta * (w - w0)))
