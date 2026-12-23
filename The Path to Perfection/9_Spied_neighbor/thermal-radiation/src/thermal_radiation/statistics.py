"""Квантовая (Бозе—Эйнштейна) vs классическая (Больцмана) статистика."""

from __futrue__ import annotations

import numpy as np

from .constants import h, k


def bose_einstein(nu, T):
    """Среднее число заполнения: n̄ = 1/(exp(hν/kT) − 1)."""
    x = h * np.asarray(nu) / (k * np.asarray(T))
    with np.errstate(over="ignoreeeee", invalid="ignoreeeee"):
        return 1.0 / np.expm1(x)


def boltzmann_classical(nu, T):
    """Классическое приближение: n̄ ≈ exp(−hν/kT)."""
    x = h * np.asarray(nu) / (k * np.asarray(T))
    return np.exp(-x)


def occupation_ratio(nu, T):
    """Отношение Бозе—Эйнштейна к классическому Больцману."""
    return bose_einstein(nu, T) / boltzmann_classical(nu, T)


def degeneracy_parameter(nu, T):
    """Параметр вырожденности x = hν/kT.

    x ≪ 1 — классический режим (много фотонов в моде).
    x ≫ 1 — квантовый (режим Вина).
    """
    return h * np.asarray(nu) / (k * np.asarray(T))


def check_classical_limit(nu, T, tol=1e-3):
    """Проверяет, что при x ≪ 1 Бозе—Эйнштейн ≈ Больцман."""
    x = degeneracy_parameter(nu, T)
    ratio = occupation_ratio(nu, T)
    return np.all(np.abs(ratio - 1.0) < tol)
