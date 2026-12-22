"""Эпистемическая энтропия: второй закон как следствие ограниченности."""

from __future__ import annotations
from collections import Counter
from typing import Iterable
import math

from .observer import Observer


def shannon_entropy(symbols: Iterable) -> float:
    """Энтропия Шеннона в битах."""
    c = Counter(symbols)
    total = sum(c.values())
    if total == 0:
        return 0.0
    return -sum((n / total) * math.log2(n / total) for n in c.values())


def coarse_grain(states: Iterable, cells: int = 8) -> list[int]:
    """Грубое усреднение: разбиение на cells ячеек."""
    states = list(states)
    if not states:
        return []
    step = max(1, len(states) // cells)
    return [hash(tuple(states[i:i + step])) % cells
            for i in range(0, len(states), step)]


def effective_entropy(sequence: list, observer: Observer) -> float:
    """
    S_eff(t) = S(грубое усреднение последовательности).
    Ограниченный наблюдатель не различает микроструктуру.
    """
    max_cells = max(2, observer.budget // 100)
    coarse = coarse_grain(sequence, cells=max_cells)
    return shannon_entropy(coarse)


def entropy_curve(sequence: list, observer: Observer,
                  window: int = 10) -> list[float]:
    """Кривая роста эффективной энтропии."""
    result = []
    for i in range(window, len(sequence) + 1):
        result.append(effective_entropy(sequence[i - window:i], observer))
    return result
