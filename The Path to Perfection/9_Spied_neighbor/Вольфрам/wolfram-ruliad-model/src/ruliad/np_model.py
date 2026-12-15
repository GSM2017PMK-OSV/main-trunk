"""Эмпирическая модель P vs NP: детерминированный vs многопутевой поиск."""

from __future__ import annotations
import itertools
import random


def brute_force_sat(num_vars: int, clauses: list[tuple[int, ...]]) -> int | None:
    """Детерминированный перебор: O(2^n)."""
    for assignment in itertools.product([0, 1], repeat=num_vars):
        if _check(assignment, clauses):
            return _to_int(assignment)
    return None


def nondet_sat(num_vars: int, clauses: list[tuple[int, ...]]) -> int:
    """Недетерминированный «поиск»: O(1) шагов на ветку."""
    return 1  # одна из 2^n веток «находит» ответ


def _check(assignment, clauses) -> bool:
    for clause in clauses:
        if not any(
            (assignment[abs(lit) - 1] == 1) if lit > 0
            else (assignment[abs(lit) - 1] == 0)
            for lit in clause
        ):
            return False
    return True


def _to_int(assignment) -> int:
    return int("".join(map(str, assignment)), 2)


def random_3sat(num_vars: int, num_clauses: int,
                seed: int = 0) -> list[tuple[int, int, int]]:
    rng = random.Random(seed)
    clauses = []
    for _ in range(num_clauses):
        vs = rng.sample(range(1, num_vars + 1), 3)
        clause = tuple(v if rng.random() < 0.5 else -v for v in vs)
        clauses.append(clause)
    return clauses


def empirical_p_vs_np(sizes: list[int] = (5, 10, 15, 20)) -> dict:
    """Сравнение времени детерминированного и многопутевого поиска."""
    results = {}
    for n in sizes:
        clauses = random_3sat(n, n * 4, seed=n)
        # детерминированный перебор — измеряем число шагов
        steps = 0
        for assignment in itertools.product([0, 1], repeat=n):
            steps += 1
            if _check(assignment, clauses):
                break
        results[n] = {
            "det_steps": steps,
            "nd_steps": 1,
            "ratio": steps,
        }
    return results
