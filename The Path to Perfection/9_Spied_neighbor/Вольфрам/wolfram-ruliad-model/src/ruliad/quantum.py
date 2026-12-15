"""
Симулятор квантовых путей — для проверки скепсиса Вольфрама.

Вольфрам утверждает: даже если квантовая система реализует
суперпозицию всех путей, извлечь единый ответ для NP-полной
задачи за полиномиальное число измерений нельзя.

Модуль позволяет эмпирически проверить это на малых n.
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class QuantumState:
    """Суперпозиция базисных состояний |x> с амплитудами."""
    amplitudes: dict[int, complex] = field(default_factory=dict)

    def __post_init__(self):
        self._normalize()

    def _normalize(self):
        norm = math.sqrt(sum(abs(a) ** 2 for a in self.amplitudes.values()))
        if norm > 0:
            self.amplitudes = {k: v / norm for k, v in self.amplitudes.items()}

    def measure(self, rng: random.Random | None = None) -> int:
        """Измерение: возвращает x с вероятностью |a_x|^2."""
        rng = rng or random
        r = rng.random()
        cum = 0.0
        for k, a in self.amplitudes.items():
            cum += abs(a) ** 2
            if r <= cum:
                return k
        return max(self.amplitudes, key=lambda k: abs(self.amplitudes[k]))

    def probability_of(self, predicate: Callable[[int], bool]) -> float:
        return sum(abs(a) ** 2 for k, a in self.amplitudes.items()
                   if predicate(k))

    def entropy(self) -> float:
        """Энтропия фон Неймана (в битах)."""
        return -sum(abs(a) ** 2 * math.log2(abs(a) ** 2)
                    for a in self.amplitudes.values() if abs(a) > 1e-12)


def uniform_superposition(n: int) -> QuantumState:
    """Равномерная суперпозиция по 2^n базисным состояниям."""
    size = 2 ** n
    amp = 1.0 / math.sqrt(size)
    return QuantumState({x: complex(amp, 0) for x in range(size)})


def grover_iteration(state: QuantumState, marked: set[int]) -> QuantumState:
    """
    Один шаг алгоритма Гровера: оракул + диффузия.
    Для NP-полной задачи marked — множество решений.
    """
    # Оракул: инвертирует фазу помеченных
    new_amps = {}
    for k, a in state.amplitudes.items():
        new_amps[k] = -a if k in marked else a

    # Диффузия: инверсия относительно среднего
    mean = sum(new_amps.values()) / len(new_amps)
    diffused = {k: 2 * mean - v for k, v in new_amps.items()}
    return QuantumState(diffused)


def grover_search(n: int, marked: set[int],
                  iterations: int | None = None) -> dict:
    """
    Симуляция поиска Гровера.

    Возвращает вероятность найти решение после k итераций
    и число измерений до первого попадания (эмпирически).
    """
    state = uniform_superposition(n)
    size = 2 ** n
    if iterations is None:
        iterations = int(math.pi / 4 * math.sqrt(size))

    history = []
    for it in range(iterations):
        state = grover_iteration(state, marked)
        p = state.probability_of(lambda x: x in marked)
        history.append(p)

    return {
        "n": n,
        "size": size,
        "iterations": iterations,
        "final_probability": history[-1] if history else 0.0,
        "history": history,
    }


def wolfram_skepticism_test(n_values: list[int] = (4, 6, 8)) -> dict:
    """
    Эмпирическая проверка тезиса Вольфрама:
    для NP-полной задачи (SAT) с малым числом решений
    квантовый поиск не даёт полиномиального преимущества.

    Сравниваем: вероятность найти решение за k итераций Гровера
    vs классический перебор.
    """
    from .np_model import random_3sat, _check

    results = {}
    for n in n_values:
        clauses = random_3sat(n, n * 4, seed=n)
        # находим все решения классически
        marked = set()
        for x in range(2 ** n):
            assignment = [(x >> (n - 1 - i)) & 1 for i in range(n)]
            if _check(assignment, clauses):
                marked.add(x)

        if not marked:
            results[n] = {"solutions": 0, "note": "no solutions"}
            continue

        grover = grover_search(n, marked)
        results[n] = {
            "solutions": len(marked),
            "total": 2 ** n,
            "grover_iterations": grover["iterations"],
            "final_probability": grover["final_probability"],
            "classical_expected": len(marked) / (2 ** n),
        }
    return results
