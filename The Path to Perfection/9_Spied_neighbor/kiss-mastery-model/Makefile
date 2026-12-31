.PHONY: install test lint sim plots clean

install:
	pip install -e ".[dev]"

test:
	pytest -q --cov=src/kiss_model --cov-report=term-missing

lint:
	ruff check src tests scripts
	mypy src

sim:
	python scripts/run_simulation.py

plots:
	python scripts/make_plots.py

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -name "*.png" -delete
