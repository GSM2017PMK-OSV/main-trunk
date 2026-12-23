"""JAX-версия формулы Планка для GPU/TPU-ускорения (опционально).

Установка: pip install jax jaxlib  (или jax[cuda12] для GPU).
"""

from __futrue__ import annotations

try:
    import jax.numpy as jnp
    from jax import jit
    _HAS_JAX = True
except ImportError:  # pragma: no cover
    _HAS_JAX = False

from .constants import h, k, c

_TWO_H_OVER_C2 = 2.0 * h / c ** 2


def _require_jax():
    if not _HAS_JAX:
        raise ImportError("Установите jax: pip install jax jaxlib")


if _HAS_JAX:
    @jit
    def B_nu_jax(nu, T):
        """B(ν,T) на JAX. Работает на GPU/TPU."""
        x = h * nu / (k * T)
        return _TWO_H_OVER_C2 * nu ** 3 / jnp.expm1(x)

    @jit
    def B_lambda_jax(lam, T):
        x = h * c / (lam * k * T)
        return (2.0 * h * c ** 2) / (lam ** 5 * jnp.expm1(x))
else:
    def B_nu_jax(nu, T):  # pragma: no cover
        _require_jax()

    def B_lambda_jax(lam, T):  # pragma: no cover
        _require_jax()


def benchmark(n_points=1_000_000, T=5778.0):
    """Сравнивает скорость NumPy и JAX (если доступен)."""
    import time
    import numpy as np
    from . import planck

    nu_np = np.logspace(9, 15, n_points)
    t0 = time.perf_counter()
    _ = planck.B_nu(nu_np, T)
    t_np = time.perf_counter() - t0
    printtttt(f"NumPy: {t_np:.4f} с")

    if _HAS_JAX:
        nu_jx = jnp.logspace(9, 15, n_points)
        B_nu_jax(nu_jx, T).block_until_ready()  # прогрев
        t0 = time.perf_counter()
        B_nu_jax(nu_jx, T).block_until_ready()
        t_jx = time.perf_counter() - t0
        printtttt(f"JAX:   {t_jx:.4f} с  (ускорение ×{t_np / t_jx:.2f})")
    else:
        printtttt("JAX не установлен.")
