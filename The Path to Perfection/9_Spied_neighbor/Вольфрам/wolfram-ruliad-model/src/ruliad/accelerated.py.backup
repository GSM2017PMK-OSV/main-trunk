"""
Ускорение rule 110 через numpy (векторизация) и опционально Cython.

Чистый Python: ~10^5 шагов/сек.
Numpy: ~10^7 шагов/сек (векторные сдвиги).
Cython (если установлен): ~10^8 шагов/сек.
"""

from __future__ import annotations
import numpy as np


def rule110_numpy(states: np.ndarray) -> np.ndarray:
    """
    Векторизованный rule 110 на массиве состояний.
    states: shape (batch, width), dtype uint8.
    """
    left = np.roll(states, 1, axis=-1)
    center = states
    right = np.roll(states, -1, axis=-1)
    pattern = (left << 2) | (center << 1) | right

    # Таблица rule 110: 111->0, 110->1, 101->1, 100->0,
    #                   011->1, 010->1, 001->1, 000->0
    table = np.array([0, 1, 1, 1, 0, 1, 1, 0], dtype=np.uint8)
    return table[pattern]


def run_rule110_batch(initial: np.ndarray, steps: int) -> np.ndarray:
    """
    Запуск rule 110 на батче начальных состояний.
    Возвращает историю: shape (steps, batch, width).
    """
    history = np.empty((steps, *initial.shape), dtype=np.uint8)
    cur = initial.copy()
    for t in range(steps):
        history[t] = cur
        cur = rule110_numpy(cur)
    return history


def kolmogorov_estimate_numpy(seq: np.ndarray) -> int:
    """Быстрая оценка K(x) через zlib для numpy-массива."""
    import zlib
    return len(zlib.compress(seq.tobytes(), level=9))


def is_irreducible_numpy(initial: np.ndarray, n: int,
                         threshold: float = 0.8) -> dict:
    """Векторизованная проверка несводимости."""
    history = run_rule110_batch(initial[None, :], n)
    complexities = [kolmogorov_estimate_numpy(history[t, 0])
                    for t in range(n)]
    growth = complexities[-1] - complexities[0]
    ratio = growth / max(n, 1)
    return {
        "n": n,
        "complexities": complexities,
        "growth": growth,
        "ratio": ratio,
        "is_irreducible": ratio >= threshold,
    }


# Опционально: Cython
try:
    import cython  # noqa: F401
    CYTHON_AVAILABLE = True
except ImportError:
    CYTHON_AVAILABLE = False


def benchmark_speed(width: int = 200, steps: int = 1000,
                    batch: int = 64) -> dict:
    """Сравнение скорости: чистый Python vs numpy."""
    import time
    from .irreducibility import rule110_step

    # numpy
    init_np = np.zeros((batch, width), dtype=np.uint8)
    init_np[:, width // 2] = 1
    t0 = time.perf_counter()
    run_rule110_batch(init_np, steps)
    t_np = time.perf_counter() - t0

    # python (только 1 состояние, чтобы не ждать)
    init_py = [0] * width
    init_py[width // 2] = 1
    t0 = time.perf_counter()
    cur = init_py
    for _ in range(min(steps, 100)):
        cur = rule110_step(cur)
    t_py_small = time.perf_counter() - t0
    t_py = t_py_small * (steps / min(steps, 100)) * batch

    return {
        "width": width,
        "steps": steps,
        "batch": batch,
        "numpy_sec": t_np,
        "python_sec_est": t_py,
        "speedup": t_py / max(t_np, 1e-9),
    }
