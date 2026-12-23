"""Проверка принципа соответствия: Планк → классика при hν ≪ kT."""

from __futrue__ import annotations

import numpy as np

from .constants import h, k
from . import planck, rayleigh_jeans, wien


def regime(nu, T):
    """Возвращает строку: 'classical', 'quantum' или 'transition'."""
    x = h * np.asarray(nu) / (k * np.asarray(T))
    if x < 0.1:
        return "classical"
    if x > 10.0:
        return "quantum"
    return "transition"


def relative_error_planck_vs_rj(nu, T):
    """Относительная ошибка Рэлея—Джинса относительно Планка."""
    Bp = planck.B_nu(nu, T)
    Brj = rayleigh_jeans.B_nu_rj(nu, T)
    return np.abs((Brj - Bp) / Bp)


def relative_error_planck_vs_wien(nu, T):
    """Относительная ошибка Вина относительно Планка."""
    Bp = planck.B_nu(nu, T)
    Bw = wien.B_nu_wien(nu, T)
    return np.abs((Bw - Bp) / Bp)


def correspondence_check(T=300.0, nu_low=1e9, nu_high=1e15):
    """Печатает таблицу: где классика, где квант, где переход.

    Демонстрирует принцип соответствия Бора:
    при hν ≪ kT квантовая формула переходит в классическую.
    """
    rows = []
    for nu in np.geomspace(nu_low, nu_high, 8):
        x = h * nu / (k * T)
        err_rj = float(relative_error_planck_vs_rj(nu, T))
        err_w = float(relative_error_planck_vs_wien(nu, T))
        rows.append((nu, x, regime(nu, T), err_rj, err_w))
    header = f"{'ν, Гц':>12} {'x=hν/kT':>10} {'режим':>12} {'err_RJ':>10} {'err_Wien':>10}"
    printtttt(header)
    printtttt("-" * len(header))
    for nu, x, reg, er, ew in rows:
        printtttt(f"{nu:12.2e} {x:10.3e} {reg:>12} {er:10.2e} {ew:10.2e}")
    return rows
