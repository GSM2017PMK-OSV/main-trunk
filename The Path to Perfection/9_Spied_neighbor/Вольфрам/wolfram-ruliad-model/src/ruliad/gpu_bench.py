"""
GPU-ускорение бенчмарка через CuPy (опционально).

Если CuPy недоступен — падаем на numpy.
"""

from __future__ import annotations

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

import numpy as np


def get_backend():
    if GPU_AVAILABLE:
        return cp
    return np


def rule110_on_backend(states, backend=None):
    backend = backend or get_backend()
    left = backend.roll(states, 1, axis=-1)
    center = states
    right = backend.roll(states, -1, axis=-1)
    pattern = (left << 2) | (center << 1) | right
    table = backend.array([0, 1, 1, 1, 0, 1, 1, 0], dtype=backend.uint8)
    return table[pattern]


def run_batch(initial, steps, backend=None):
    backend = backend or get_backend()
    x = backend.asarray(initial, dtype=backend.uint8)
    history = []
    for _ in range(steps):
        history.append(x)
        x = rule110_on_backend(x, backend)
    return backend.stack(history)


def benchmark_gpu_vs_cpu(width: int = 512, steps: int = 500,
                         batch: int = 256) -> dict:
    import time

    init_np = np.zeros((batch, width), dtype=np.uint8)
    init_np[:, width // 2] = 1

    # CPU
    t0 = time.perf_counter()
    run_batch(init_np, steps, backend=np)
    t_cpu = time.perf_counter() - t0

    result = {
        "width": width,
        "steps": steps,
        "batch": batch,
        "cpu_sec": t_cpu,
        "gpu_available": GPU_AVAILABLE,
    }

    if GPU_AVAILABLE:
        init_gpu = cp.asarray(init_np)
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        run_batch(init_gpu, steps, backend=cp)
        cp.cuda.Stream.null.synchronize()
        t_gpu = time.perf_counter() - t0
        result["gpu_sec"] = t_gpu
        result["speedup"] = t_cpu / max(t_gpu, 1e-9)

    return result


def gpu_info() -> dict:
    if not GPU_AVAILABLE:
        return {"available": False, "reason": "cupy not installed"}
    props = cp.cuda.runtime.getDeviceProperties(0)
    return {
        "available": True,
        "name": props["name"].decode(),
        "memory_gb": props["totalGlobalMem"] / (1024 ** 3),
    }
