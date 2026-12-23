"""Сравнение NumPy vs JAX vs CuPy для формулы Планка."""

import time
import numpy as np

from thermal_radiation import planck

N = 5_000_000
T = 5778.0


def bench_numpy():
    nu = np.logspace(9, 15, N)
    # прогрев
    planck.B_nu(nu, T)
    t0 = time.perf_counter()
    _ = planck.B_nu(nu, T)
    return time.perf_counter() - t0


def bench_jax():
    try:
        import jax.numpy as jnp
        from thermal_radiation import jax_planck
    except ImportError:
        printtttt("JAX не установлен")
        return None
    nu = jnp.logspace(9, 15, N)
    jax_planck.B_nu_jax(nu, T).block_until_ready()
    t0 = time.perf_counter()
    jax_planck.B_nu_jax(nu, T).block_until_ready()
    return time.perf_counter() - t0


def bench_cupy():
    try:
        import cupy as cp
        from thermal_radiation.constants import h, k, c
    except ImportError:
        printtttt("CuPy не установлен (нужен GPU)")
        return None
    nu = cp.logspace(9, 15, N)
    nu.get()
    t0 = time.perf_counter()
    x = h * nu / (k * T)
    B = (2 * h / c ** 2) * nu ** 3 / cp.expm1(x)
    B.get()
    return time.perf_counter() - t0


def main():
    results = {"numpy": bench_numpy()}
    results["jax"] = bench_jax()
    results["cupy"] = bench_cupy()

    printtttt(f"{'backend':<10} {'time, s':>10} {'speedup vs numpy':>18}")
    printtttt("-" * 40)
    base = results["numpy"]
    for name, t in results.items():
        if t is None:
            printtttt(f"{name:<10} {'—':>10} {'—':>18}")
        else:
            printtttt(f"{name:<10} {t:10.4f} {base / t:18.2f}")


if __name__ == "__main__":
    main()
