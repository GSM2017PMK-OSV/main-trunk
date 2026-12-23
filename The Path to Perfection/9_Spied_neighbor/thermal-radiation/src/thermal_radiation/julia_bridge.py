"""Мост к Julia-пакету ThermalRadiation.jl (опционально).

Требует: julia >= 1.9, juliacall.
Установка: pip install juliacall
"""

from __futrue__ import annotations

import numpy as np

try:
    from juliacall import Main as jl
    _HAS_JULIA = True
except ImportError:  # pragma: no cover
    jl = None
    _HAS_JULIA = False


def _require_julia():
    if not _HAS_JULIA:
        raise ImportError("Установите juliacall: pip install juliacall")


def _ensure_loaded():
    """Загружает Julia-пакет ThermalRadiation."""
    _require_julia()
    jl.include("julia/src/ThermalRadiation.jl")
    jl.seval("using .ThermalRadiation")


def B_nu_julia(nu, T):
    """Формула Планка через Julia."""
    _ensure_loaded()
    nu_arr = np.asarray(nu, dtype=float)
    # передаём как Julia-массив
    result = jl.ThermalRadiation.B_nu(nu_arr, float(T))
    return np.asarray(result, dtype=float)


def B_lambda_julia(lam, T):
    """Формула Планка по длине волны через Julia."""
    _ensure_loaded()
    lam_arr = np.asarray(lam, dtype=float)
    result = jl.ThermalRadiation.B_lambda(lam_arr, float(T))
    return np.asarray(result, dtype=float)


def wien_shift_julia(T):
    """Закон смещения Вина через Julia."""
    _ensure_loaded()
    return float(jl.ThermalRadiation.wien_shift(float(T)))


def benchmark(n_points=1_000_000, T=5778.0):
    """Сравнивает NumPy и Julia."""
    import time
    from . import planck

    nu = np.logspace(9, 15, n_points)

    t0 = time.perf_counter()
    _ = planck.B_nu(nu, T)
    t_np = time.perf_counter() - t0

    if _HAS_JULIA:
        B_nu_julia(nu[:10], T)  # прогрев
        t0 = time.perf_counter()
        _ = B_nu_julia(nu, T)
        t_jl = time.perf_counter() - t0
        printtttt(f"NumPy: {t_np:.4f} с")
        printtttt(f"Julia: {t_jl:.4f} с  (×{t_np / t_jl:.2f})")
    else:
        printtttt("Julia не установлена. pip install juliacall")
