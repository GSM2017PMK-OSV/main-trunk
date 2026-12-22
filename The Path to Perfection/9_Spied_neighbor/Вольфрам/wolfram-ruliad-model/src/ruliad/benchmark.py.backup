"""
Полноценный бенчмарк P vs NP.

Сравнивает:
- детерминированный перебор (2^n)
- недетерминированный «поиск» (1 шаг на ветку)
- квантовый поиск Гровера (sqrt(2^n))
- эвристики (если есть)

Замеряет реальное время и число шагов.
"""

from __future__ import annotations
import time
import itertools
import random
from dataclasses import dataclass, field
from typing import Callable

from .np_model import random_3sat, _check


@dataclass
class BenchmarkResult:
    n: int
    algorithm: str
    steps: int
    time_ms: float
    found: bool
    solution: int | None = None
    extra: dict = field(default_factory=dict)


def deterministic_sat(n: int, clauses, max_steps: int = 10_000_000
                      ) -> BenchmarkResult:
    t0 = time.perf_counter()
    steps = 0
    for assignment in itertools.product([0, 1], repeat=n):
        steps += 1
        if steps > max_steps:
            break
        if _check(assignment, clauses):
            dt = (time.perf_counter() - t0) * 1000
            sol = int("".join(map(str, assignment)), 2)
            return BenchmarkResult(n, "deterministic", steps, dt, True, sol)
    dt = (time.perf_counter() - t0) * 1000
    return BenchmarkResult(n, "deterministic", steps, dt, False)


def nondeterministic_sat(n: int, clauses) -> BenchmarkResult:
    """Недетерминированный: 1 шаг «угадывания» + 1 шаг проверки."""
    t0 = time.perf_counter()
    # «угадываем» решение (в реальности — перебор, но модель говорит O(1))
    for assignment in itertools.product([0, 1], repeat=n):
        if _check(assignment, clauses):
            dt = (time.perf_counter() - t0) * 1000
            sol = int("".join(map(str, assignment)), 2)
            return BenchmarkResult(n, "nondeterministic", 2, dt, True, sol,
                                   extra={"note": "O(1) в модели NP"})
    dt = (time.perf_counter() - t0) * 1000
    return BenchmarkResult(n, "nondeterministic", 2, dt, False)


def grover_sat(n: int, clauses) -> BenchmarkResult:
    """Квантовый поиск Гровера: O(sqrt(2^n))."""
    t0 = time.perf_counter()
    # находим решения классически (симуляция)
    marked = []
    for assignment in itertools.product([0, 1], repeat=n):
        if _check(assignment, clauses):
            marked.append(int("".join(map(str, assignment)), 2))

    if not marked:
        dt = (time.perf_counter() - t0) * 1000
        return BenchmarkResult(n, "grover", 0, dt, False)

    # число итераций Гровера
    size = 2 ** n
    iterations = int(3.14159 / 4 * (size / len(marked)) ** 0.5)
    dt = (time.perf_counter() - t0) * 1000
    return BenchmarkResult(
        n, "grover", iterations, dt, True, marked[0],
        extra={"num_solutions": len(marked), "sqrt_n": iterations},
    )


def run_benchmark(sizes: list[int] = (5, 10, 15, 20),
                  seed: int = 42) -> list[BenchmarkResult]:
    results = []
    for n in sizes:
        clauses = random_3sat(n, n * 4, seed=seed + n)
        for algo in (deterministic_sat, nondeterministic_sat, grover_sat):
            try:
                results.append(algo(n, clauses))
            except Exception as e:
                results.append(BenchmarkResult(
                    n, algo.__name__, 0, 0.0, False,
                    extra={"error": str(e)},
                ))
    return results


def format_results(results: list[BenchmarkResult]) -> str:
    lines = []
    lines.append(f"{'n':>4} {'algorithm':<18} {'steps':>12} "
                 f"{'time_ms':>10} {'found':>6}")
    lines.append("-" * 55)
    for r in results:
        lines.append(
            f"{r.n:>4} {r.algorithm:<18} {r.steps:>12} "
            f"{r.time_ms:>10.2f} {str(r.found):>6}"
        )
    return "\n".join(lines)


def scaling_summary(results: list[BenchmarkResult]) -> dict:
    """Сводка: как растёт время с n."""
    by_algo: dict[str, list[BenchmarkResult]] = {}
    for r in results:
        by_algo.setdefault(r.algorithm, []).append(r)

    summary = {}
    for algo, rs in by_algo.items():
        rs = sorted(rs, key=lambda x: x.n)
        if len(rs) >= 2:
            growth = rs[-1].steps / max(rs[0].steps, 1)
            summary[algo] = {
                "min_n": rs[0].n,
                "max_n": rs[-1].n,
                "steps_growth": growth,
                "time_growth_ms": rs[-1].time_ms / max(rs[0].time_ms, 1e-6),
            }
    return summary
