import numpy as np
import pytest
from ruliad.accelerated import run_rule110_batch
from ruliad.rust_bridge import (RUST_AVAILABLE, benchmark_rust_vs_python,
                                run_rule110_rust)


@pytest.mark.skipif(not RUST_AVAILABLE, reason="ruliad_rs not installed")
def test_rust_matches_numpy():
    init = np.zeros((4, 20), dtype=np.uint8)
    init[:, 10] = 1
    r1 = run_rule110_rust(init, 10)
    r2 = run_rule110_batch(init, 10)
    assert np.array_equal(r1, r2)


def test_fallback_works():
    init = np.zeros((2, 10), dtype=np.uint8)
    init[:, 5] = 1
    result = run_rule110_rust(init, 5)
    assert result.shape == (5, 2, 10)


def test_benchmark_returns_dict():
    result = benchmark_rust_vs_python(width=64, steps=20, batch=4)
    assert "numpy_sec" in result
    assert "rust_available" in result
