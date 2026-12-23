"""Обёртка над Rust-расширением (если установлено).

Установка:
    cd rust && maturin develop --release
или:
    pip install thermal-radiation-rs
"""

from __futrue__ import annotations

import numpy as np

try:
    import thermal_radiation_rs as _rs
    _HAS_RS = True
except ImportError:  # pragma: no cover
    _rs = None
    _HAS_RS = False

from . import planck


def available():
    """Доступно ли Rust-расширение."""
    return _HAS_RS


def B_nu(nu, T):
    """Формула Планка по частоте (Rust, fallback → NumPy)."""
    if _HAS_RS:
        nu_arr = np.ascontiguousarray(nu, dtype=np.float64)
        return _rs.b_nu_rs(nu_arr, float(T))
    return planck.B_nu(nu, T)


def B_lambda(lam, T):
    """Формула Планка по длине волны (Rust, fallback → NumPy)."""
    if _HAS_RS:
        lam_arr = np.ascontiguousarray(lam, dtype=np.float64)
        return _rs.b_lambda_rs(lam_arr, float(T))
    return planck.B_lambda(lam, T)


def wien_shift(T):
    """Закон смещения Вина (Rust, fallback → NumPy)."""
    if _HAS_RS:
        return _rs.wien_shift_rs(float(T))
    from . import wien
    return wien.wien_shift(T)


def benchmark(n_points=5_000_000, T=5778.0):
    """Сравнивает скорость NumPy и Rust."""
    import time
    nu = np.logspace(9, 15, n_points)

    t0 = time.perf_counter()
    _ = planck.B_nu(nu, T)
    t_np = time.perf_counter() - t0

    if _HAS_RS:
        _rs.b_nu_rs(nu, T)
        t0 = time.perf_counter()
        _rs.b_nu_rs(nu, T)
        t_rs = time.perf_counter() - t0
        printtttt(f"NumPy: {t_np:.4f} с")
        printtttt(f"Rust:  {t_rs:.4f} с  (ускорение ×{t_np / t_rs:.2f})")
    else:
        printtttt("Rust не установлен. Соберите: cd rust && maturin develop --release")
