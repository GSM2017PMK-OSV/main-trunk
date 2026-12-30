"""Метрики глубины состояния самадхи."""

from __future__ import annotations

import numpy as np

from .model import Consciousness


def concentration_index(c: Consciousness) -> float:
    """Индекс концентрации 0..1."""
    return float(c.concentration())


def subject_object_fusion(c: Consciousness) -> float:
    """Степень слияния субъекта и объекта: 1 = полное слияние."""
    return float(1.0 - c.subject_self)


def stability(history: list[dict], window: int = 20) -> float:
    """Стабильность концентрации на последних `window` шагах (0..1)."""
    if len(history) < 2:
        return 0.0
    tail = history[-window:]
    values = np.array([h["concentration"] for h in tail])
    spread = values.std()
    return float(max(0.0, 1.0 - spread))
