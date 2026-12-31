from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np


class Zone(IntEnum):
    BASEMENT = 0
    PANTRY = 1
    KITCHEN = 2
    VERANDA = 3
    STOVE = 4


@dataclass
class State:
    names: list[str]
    n: np.ndarray
    e: np.ndarray
    p: np.ndarray
    h: np.ndarray  # int zone
    strategy: np.ndarray  # 0=C, 1=D

    @classmethod
    def zeros(cls, names: list[str]) -> "State":
        k = len(names)
        return cls(
            names=names,
            n=np.full(k, 10.0),
            e=np.full(k, 0.5),
            p=np.full(k, 0.3),
            h=np.zeros(k, dtype=int),
            strategy=np.zeros(k, dtype=int),
        )

    def copy(self) -> "State":
        return State(self.names, self.n.copy(), self.e.copy(),
                     self.p.copy(), self.h.copy(), self.strategy.copy())
