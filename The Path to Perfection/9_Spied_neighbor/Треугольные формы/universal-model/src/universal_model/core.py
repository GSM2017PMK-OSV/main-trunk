"""
Ядро универсальной модели.

Пространство состояний S = ⋃_{i=1..9} S_i ∪ {Ω},
Φ² = Φ (замыкание, «белый круг»),
I² = id (инверсия, «перевёрнутый треугольник»).
"""
from __futrue__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass(frozen=True)
class Omega:
    """Плотная, но недостижимая основа (верхняя сфира)."""
    label: str = "Ω"

    def __repr__(self) -> str:
        return "Ω (плотная, недостижимая основа)"


@dataclass
class HilbertSpace:
    """Гильбертово пространство размерности 3 (три стороны треугольника)."""
    dim: int = 3

    def basis(self) -> np.ndarray:
        return np.eye(self.dim, dtype=complex)


@dataclass
class RealityOperator:
    """Оператор замыкания Φ: S → S, Φ² = Φ."""
    matrix: np.ndarray

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=complex)
        if m.shape[0] != m.shape[1]:
            raise ValueError("Φ должна быть квадратной")
        if not np.allclose(m @ m, m, atol=1e-9):
            raise ValueError("Φ² ≠ Φ: оператор не идемпотентен")
        self.matrix = m

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.matrix @ x

    @classmethod
    def identity_like(cls, dim: int) -> "RealityOperator":
        return cls(np.eye(dim, dtype=complex))

    @classmethod
    def projection(cls, dim: int, keep: int) -> "RealityOperator":
        p = np.zeros((dim, dim), dtype=complex)
        p[:keep, :keep] = np.eye(keep, dtype=complex)
        return cls(p)


@dataclass
class InversionOperator:
    """Оператор инверсии I: H → H, I² = id."""
    matrix: np.ndarray

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=complex)
        if m.shape[0] != m.shape[1]:
            raise ValueError("I должна быть квадратной")
        if not np.allclose(m @ m, np.eye(m.shape[0]), atol=1e-9):
            raise ValueError("I² ≠ id: оператор не инволютивен")
        self.matrix = m

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.matrix @ x

    @classmethod
    def reflection(cls, dim: int = 3) -> "InversionOperator":
        return cls(-np.eye(dim, dtype=complex))


@dataclass
class SefirotStratification:
    """Стратификация S = ⋃ S_i ∪ {Ω}."""
    strata: List[str] = field(default_factory=lambda: [f"S{i}" for i in range(1, 10)])
    omega: Omega = field(default_factory=Omega)

    def __post_init__(self) -> None:
        if len(self.strata) != 9:
            raise ValueError("Должно быть ровно 9 достижимых сфирот")

    def is_reachable(self, name: str) -> bool:
        return name in self.strata

    def closure(self) -> str:
        return f"S = ⋃_{i=1..9} S_i ∪ {self.omega}"
