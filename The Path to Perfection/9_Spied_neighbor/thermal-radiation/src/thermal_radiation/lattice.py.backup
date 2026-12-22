"""Динамика решётки фотонов: квантовая оптика теплового поля."""

from __future__ import annotations

import numpy as np

from .constants import h, k
from .quantum_optics import mean_photon_number, second_order_correlation


def sample_photon_numbers(nu, T, size=10000, seed=42):
    """Сэмплирует числа фотонов из геометрического распределения."""
    rng = np.random.default_rng(seed)
    nbar = mean_photon_number(nu, T)
    # геометрическое: P(n) = (1/(1+nbar)) · (nbar/(1+nbar))^n
    p = 1.0 / (1.0 + nbar)
    if p <= 0 or p >= 1:
        return np.zeros(size, dtype=int)
    return rng.geometric(p, size=size) - 1


def empirical_g2(counts):
    """Эмпирическая корреляция второго порядка по выборке чисел фотонов."""
    counts = np.asarray(counts, dtype=float)
    mean = np.mean(counts)
    var = np.var(counts)
    return 2.0 + (var - mean) / (mean ** 2) if mean > 0 else np.nan


def check_bunching(nu, T, size=50000, seed=42):
    """Проверяет, что эмпирическая g⁽²⁾ ≈ 2 (bunching)."""
    counts = sample_photon_numbers(nu, T, size=size, seed=seed)
    g2_emp = empirical_g2(counts)
    return {
        "g2_empirical": float(g2_emp),
        "g2_theory": float(second_order_correlation(nu, T)),
        "n_samples": size,
        "mean_counts": float(np.mean(counts)),
    }


def two_photon_coincidence(counts_a, counts_b):
    """Корреляция между двумя модами (Hanbury Brown—Twiss)."""
    counts_a = np.asarray(counts_a, dtype=float)
    counts_b = np.asarray(counts_b, dtype=float)
    if len(counts_a) != len(counts_b):
        raise ValueError("Длины выборок должны совпадать")
    mean_a = np.mean(counts_a)
    mean_b = np.mean(counts_b)
    if mean_a == 0 or mean_b == 0:
        return np.nan
    return float(np.mean(counts_a * counts_b) / (mean_a * mean_b))


def thermal_state_density_matrix(nbar, n_max=20):
    """Матрица плотности одномодового теплового состояния."""
    diag = np.zeros(n_max)
    for n in range(n_max):
        diag[n] = (nbar ** n) / ((1.0 + nbar) ** (n + 1))
    diag /= np.sum(diag)  # нормировка (обрезание)
    return np.diag(diag)


def purity(nbar):
    """Чистота теплового состояния: Tr(ρ²) = 1/(1 + 2n̄)."""
    return 1.0 / (1.0 + 2.0 * nbar)


def von_neumann_entropy(nbar, n_max=200):
    """Энтропия фон Неймана теплового состояния (в натуральных единицах)."""
    p = np.array([(nbar ** n) / ((1.0 + nbar) ** (n + 1)) for n in range(n_max)])
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))
