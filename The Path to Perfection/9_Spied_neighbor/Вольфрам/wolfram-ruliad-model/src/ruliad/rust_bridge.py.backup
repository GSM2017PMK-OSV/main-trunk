"""Мост к Rust-расширению (если установлено)."""

from __future__ import annotations

try:
    import ruliad_rs
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False
    ruliad_rs = None

import numpy as np


def run_rule110_rust(initial: np.ndarray, steps: int) -> np.ndarray:
    """Быстрый запуск через Rust. Fallback — numpy."""
    if RUST_AVAILABLE:
        return np.asarray(ruliad_rs.run_rule110_batch(initial, steps))
    from .accelerated import run_rule110_batch
    return run_rule110_batch(initial, steps)


def benchmark_rust_vs_python(width: int = 512, steps: int = 500,
                             batch: int = 256) -> dict:
    import time
    from .accelerated import run_rule110_batch as np_run

    init = np.zeros((batch, width), dtype=np.uint8)
    init[:, width // 2] = 1

    t0 = time.perf_counter()
    np_run(init, steps)
    t_np = time.perf_counter() - t0

    result = {
        "width": width, "steps": steps, "batch": batch,
        "numpy_sec": t_np, "rust_available": RUST_AVAILABLE,
    }

    if RUST_AVAILABLE:
        t0 = time.perf_counter()
        run_rule110_rust(init, steps)
        t_rs = time.perf_counter() - t0
        result["rust_sec"] = t_rs
        result["speedup"] = t_np / max(t_rs, 1e-9)

    return result
