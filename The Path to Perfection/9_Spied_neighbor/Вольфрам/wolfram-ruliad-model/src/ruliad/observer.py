"""Наблюдатель с вычислительным бюджетом и субъективным временем."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Observer:
    """
    O = (B_O, tau_O).

    budget: максимальное число элементарных шагов, доступных O.
    subjective_time: счётчик шагов, воспринимаемых как «время».
    """
    budget: int = 10_000
    subjective_time: int = 0
    history: list[Any] = field(default_factory=list)

    def can_compute(self, n_steps: int) -> bool:
        return n_steps <= self.budget

    def observe(self, state: Any) -> Any:
        """Грубое усреднение: O видит только то, что влезает в бюджет."""
        self.subjective_time += 1
        self.history.append(state)
        return state

    def effective_view(self, full_state: Any) -> Any:
        """
        Если полное состояние требует больше бюджета,
        O видит лишь проекцию (упрощение).
        """
        if isinstance(full_state, (list, tuple)):
            return full_state[: max(1, self.budget // 1000)]
        return full_state

    def __repr__(self):
        return f"Observer(budget={self.budget}, t={self.subjective_time})"
