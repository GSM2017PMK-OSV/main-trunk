"""
JAX-бенчмарк: rule 110 на CPU/GPU/TPU.

JAX автоматически выбирает бэкенд:
- CPU (по умолчанию)
- GPU (если CUDA)
- TPU (если TPU VM)

Установка:
    pip install jax jaxlib
    # или для TPU:
    pip install "jax[tpu]"
"""

from __future__ import annotations

try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jax = None
    jnp = None

import time
import numpy as np


def rule110_jax(states):
    """Векторизованный rule 110 на JAX."""
    left = jnp.roll(states, 1, axis=-1)
    center = states
    right = jnp.roll(states, -1, axis=-1)
    pattern = (left << 2) | (center << 1) | right
    table = jnp.array([0, 1, 1, 1, 0, 1, 1, 0], dtype=jnp.uint8)
    return table[pattern]


def run_batch_jax(initial, steps: int):
    """Запуск на JAX с jit-компиляцией."""
    if not JAX_AVAILABLE:
        raise ImportError("JAX not installed")

    @jax.jit
    def step(x):
        return rule110_jax(x)

    @jax.jit
    def run(x, n):
        def body(i, carry):
            hist, cur = carry
            return (hist.at[i].set(cur), step(cur)), None

        hist = jnp.zeros((n, *x.shape), dtype=x.dtype)
        (final_hist, _), _ = jax.lax.scan(
            lambda carry, _: (
                (carry[0].at[0].set(carry[1]), step(carry[1])),
                None
            ),
            (hist, x),
            None,
            length=n,
        )
        return final_hist

    x = jnp.asarray(initial, dtype=jnp.uint8)
    return run(x, steps)


def backend_info() -> dict:
    if not JAX_AVAILABLE:
        return {"available": False, "reason": "jax not installed"}
    return {
        "available": True,
        "default_backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "version": jax.__version__,
    }


def benchmark_jax(width: int = 512, steps: int = 500,
                  batch: int = 256) -> dict:
    if not JAX_AVAILABLE:
        return {"available": False}

    init = np.zeros((batch, width), dtype=np.uint8)
    init[:, width // 2] = 1

    # Прогрев (jit)
    _ = run_batch_jax(init, 1)

    t0 = time.perf_counter()
    result = run_batch_jax(init, steps)
    # Синхронизация
    result.block_until_ready()
    t_jax = time.perf_counter() - t0

    return {
        "available": True,
        "backend": jax.default_backend(),
        "width": width, "steps": steps, "batch": batch,
        "jax_sec": t_jax,
        "history_shape": tuple(result.shape),
    }


def benchmark_all_backends(width: int = 512, steps: int = 500,
                           batch: int = 256) -> dict:
    """Сравнение: numpy, JAX, Rust (если есть)."""
    from ruliad.accelerated import run_rule110_batch as np_run
    from ruliad.rust_bridge import run_rule110_rust, RUST_AVAILABLE

    init = np.zeros((batch, width), dtype=np.uint8)
    init[:, width // 2] = 1

    results = {"width": width, "steps": steps, "batch": batch}

    t0 = time.perf_counter()
    np_run(init, steps)
    results["numpy_sec"] = time.perf_counter() - t0

    if JAX_AVAILABLE:
        r = benchmark_jax(width, steps, batch)
        results["jax_sec"] = r.get("jax_sec")
        results["jax_backend"] = r.get("backend")

    if RUST_AVAILABLE:
        t0 = time.perf_counter()
        run_rule110_rust(init, steps)
        results["rust_sec"] = time.perf_counter() - t0

    return results
