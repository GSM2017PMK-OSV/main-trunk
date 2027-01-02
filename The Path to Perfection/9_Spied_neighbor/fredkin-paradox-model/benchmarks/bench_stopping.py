import pytest

from fredkin.stopping import OptimalStopping


@pytest.mark.benchmark(group="stopping")
def test_bench_stopping(benchmark):
    def run():
        OptimalStopping(10.0, 9.9, 1.0, 0.05).solve()
    benchmark(run)
