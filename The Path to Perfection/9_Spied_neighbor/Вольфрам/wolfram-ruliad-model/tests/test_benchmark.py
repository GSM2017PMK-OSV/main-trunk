from ruliad.benchmark import (
    BenchmarkResult, deterministic_sat, nondeterministic_sat,
    grover_sat, run_benchmark, format_results, scaling_summary,
)
from ruliad.np_model import random_3sat


def test_deterministic_sat_finds_solution():
    clauses = [(1, 2, 3), (-1, -2, 3)]
    result = deterministic_sat(3, clauses)
    assert result.algorithm == "deterministic"
    assert result.steps > 0


def test_nondeterministic_sat():
    clauses = [(1, 2, 3)]
    result = nondeterministic_sat(3, clauses)
    assert result.steps == 2


def test_grover_sat():
    clauses = [(1, 2, 3)]
    result = grover_sat(3, clauses)
    assert result.algorithm == "grover"


def test_run_benchmark():
    results = run_benchmark(sizes=[3, 4], seed=0)
    assert len(results) == 6  # 3 алгоритма × 2 размера


def test_format_results():
    results = run_benchmark(sizes=[3], seed=0)
    text = format_results(results)
    assert "deterministic" in text
    assert "grover" in text


def test_scaling_summary():
    results = run_benchmark(sizes=[3, 5], seed=0)
    summary = scaling_summary(results)
    assert "deterministic" in summary
    assert "grover" in summary
