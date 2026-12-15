import math
import random
from ruliad.quantum import (
    QuantumState, uniform_superposition, grover_iteration,
    grover_search, wolfram_skepticism_test,
)


def test_uniform_superposition_normalized():
    state = uniform_superposition(3)
    total = sum(abs(a) ** 2 for a in state.amplitudes.values())
    assert abs(total - 1.0) < 1e-9
    assert len(state.amplitudes) == 8


def test_measure_distribution():
    state = uniform_superposition(2)
    rng = random.Random(0)
    counts = [0] * 4
    for _ in range(1000):
        counts[state.measure(rng)] += 1
    # примерно равномерно
    for c in counts:
        assert 150 < c < 350


def test_grover_iteration_preserves_norm():
    state = uniform_superposition(3)
    new = grover_iteration(state, marked={0, 1})
    total = sum(abs(a) ** 2 for a in new.amplitudes.values())
    assert abs(total - 1.0) < 1e-9


def test_grover_amplifies_marked():
    state = uniform_superposition(3)
    marked = {0}
    p0 = state.probability_of(lambda x: x in marked)
    for _ in range(2):
        state = grover_iteration(state, marked)
    p1 = state.probability_of(lambda x: x in marked)
    assert p1 > p0


def test_grover_search_returns_probability():
    result = grover_search(3, marked={0})
    assert "final_probability" in result
    assert result["final_probability"] > 0


def test_wolfram_skepticism_runs():
    results = wolfram_skepticism_test(n_values=[3, 4])
    assert len(results) == 2
