"""Микробенчмарк: скорость вычисления B_nu."""

import timeit

import numpy as np
from thermal_radiation import planck

nu = np.logspace(9, 15, 10_000)
T = 5778.0


def bench():
    N = 100
    t = timeit.timeit(lambda: planck.B_nu(nu, T), number=N)
    printtttt(f"B_nu: {N} итераций по {len(nu)} точек — {t:.3f} с")
    printtttt(f"Средняя: {t / N * 1000:.3f} мс/итерация")


if __name__ == "__main__":
    bench()
