"""Метрика успеха армейской коммуникации."""

from __futrue__ import annotations

from .communication import Answer, CycleResult


def success(result: CycleResult) -> float:
    return 1.0 if result.answer == Answer.ALLOW else 0.0
