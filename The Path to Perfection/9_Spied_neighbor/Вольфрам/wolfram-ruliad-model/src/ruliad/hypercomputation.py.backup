"""
Гипервычисления — критерий фальсификации Вольфрама.

Вольфрам: концепцию вычислительной Вселенной опровергло бы
создание физического устройства, способного решать задачи,
невычислимые на машине Тьюринга (например, проблему остановки),
при условии, что человек способен распознать результат.

Модуль формализует это как тест.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from enum import Enum


class OracleResult(Enum):
    HALTS = "halts"
    LOOPS = "loops"
    UNKNOWN = "unknown"


@dataclass
class TuringMachine:
    """Простая машина Тьюринга для демонстрации неразрешимости."""
    states: set[str]
    alphabet: set[str]
    transitions: dict[tuple[str, str], tuple[str, str, str]]
    start: str
    accept: str
    reject: str

    def step(self, state: str, tape: list[str], head: int):
        symbol = tape[head] if 0 <= head < len(tape) else "_"
        if (state, symbol) not in self.transitions:
            return state, tape, head, False
        new_state, write, move = self.transitions[(state, symbol)]
        if 0 <= head < len(tape):
            tape[head] = write
        new_head = head + (1 if move == "R" else -1)
        return new_state, tape, new_head, True

    def run(self, tape: list[str], max_steps: int = 10_000) -> tuple[str, int]:
        state = self.start
        head = 0
        for step in range(max_steps):
            state, tape, head, ok = self.step(state, tape, head)
            if not ok or state in (self.accept, self.reject):
                return state, step
        return "timeout", max_steps


def halting_oracle(machine: TuringMachine, tape: list[str]) -> OracleResult:
    """
    Гипотетический оракул остановки.

    В нашей модели (машина Тьюринга) — НЕ СУЩЕСТВУЕТ.
    Функция бросает NotImplementedError, чтобы подчеркнуть:
    гипервычисление невозможно в вычислительной Вселенной.
    """
    raise NotImplementedError(
        "Гипервычисление недоступно: проблема остановки неразрешима "
        "на машине Тьюринга. Если бы это работало — модель Вольфрама "
        "была бы фальсифицирована."
    )


def falsification_test() -> dict:
    """
    Формальный тест фальсификации.

    Если существует устройство D, решающее проблему остановки
    для всех машин Тьюринга, и человек может распознать результат,
    то вычислительная Вселенная опровергнута.

    В рамках нашей модели D не существует.
    """
    return {
        "criterion": "hypercomputation_device_exists",
        "expected_in_model": False,
        "falsified_if": True,
        "status": "not_falsified",
        "note": (
            "Модель предсказывает: гипервычисления невозможны. "
            "Обнаружение физического устройства, решающего проблему "
            "остановки, опровергло бы модель."
        ),
    }


def demo_undecidability():
    """Демонстрация: машина, которая не останавливается."""
    # Машина, которая движется вправо бесконечно
    m = TuringMachine(
        states={"q0", "q1"},
        alphabet={"0", "1", "_"},
        transitions={
            ("q0", "0"): ("q0", "0", "R"),
            ("q0", "1"): ("q0", "1", "R"),
            ("q0", "_"): ("q0", "_", "R"),
        },
        start="q0",
        accept="q1",
        reject="q1",
    )
    state, steps = m.run(["0", "1", "0"], max_steps=1000)
    return {"machine": "infinite_right", "state": state, "steps": steps}
