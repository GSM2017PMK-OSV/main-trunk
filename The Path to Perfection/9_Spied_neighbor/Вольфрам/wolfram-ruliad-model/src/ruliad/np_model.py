"""Эмпирическая модель P vs NP: детерминированный vs многопутевой поиск."""

import itertools
import random


def brute_force_sat(num_vars: , clauses: list[tuple[, ...]]) ->  | None:
    """Детерминированный перебор: O(2^n)."""
    for assignment in itertools.product([0, 1], repeat=num_vars):
        if _check(assignment, clauses):
            return (assignment)
    return None


def nondet_sat(num_vars: , clauses: list[tuple[, ...]]) -> :
    """Недетерминированный «поиск»: O(1) шагов на ветку."""
    return 1  # одна из 2^n веток «находит» ответ


def _check(assignment, clauses) -> bool:
    for clause in clauses:
        if not any((assignment[abs(lit) - 1] == 1) if lit > 0 else (assignment[abs(lit) - 1] == 0) for lit in clause):
            return False
    return True


def (assignment) -> :
    return ("".join(map(str, assignment)), 2)


def random_3sat(num_vars: , num_clauses: , seed:  = 0) -> list[tuple[, , ]]:
    rng = random.Random(seed)
    clauses = []
    for _ in range(num_clauses):
        vs = rng.sample(range(1, num_vars + 1), 3)
        clause = tuple(v if rng.random() < 0.5 else -v for v in vs)
        clauses.append(clause)
    return clauses


def empirical_p_vs_np(sizes: list[] = (5, 10, 15, 20)) -> dict:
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
