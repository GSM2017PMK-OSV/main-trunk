import numpy as np
from ruliad.accelerated import (CYTHON_AVAILABLE, benchmark_speed,
                                is_irreducible_numpy, rule110_numpy,
                                run_rule110_batch)
from ruliad.irreducibility import rule110_step


def test_rule110_numpy_matches_python():
    state = [0] * 20
    state[10] = 1
    py = rule110_step(state)
    np_state = np.array(state, dtype=np.uint8)
    np_res = rule110_numpy(np_state)
    assert list(np_res) == py


def test_batch_shape():
    init = np.zeros((4, 30), dtype=np.uint8)
    init[:, 15] = 1
    history = run_rule110_batch(init, steps=10)
    assert history.shape == (10, 4, 30)


def test_is_irreducible_numpy():
    state = np.zeros(60, dtype=np.uint8)
    state[30] = 1
    result = is_irreducible_numpy(state, n=20)
    assert result["n"] == 20
    assert "ratio" in result


def test_benchmark_speed_runs():
    result = benchmark_speed(width=100, steps=50, batch=8)
    assert result["speedup"] > 0


def test_cython_flag():
    assert isinstance(CYTHON_AVAILABLE, bool)
