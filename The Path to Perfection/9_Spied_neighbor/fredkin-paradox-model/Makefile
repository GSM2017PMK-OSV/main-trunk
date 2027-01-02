.PHONY: install test lint type demo bench clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

type:
	mypy src

demo:
	python examples/demo_paradox.py
	python examples/demo_continuous.py
	python examples/demo_bandit.py

bench:
	pytest benchmarks/bench_stopping.py --benchmark-only

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
