.PHONY: install test lint format sim plot clean

install:
	pip install -e ".[dev]"

test:
	pytest -v --cov=smam --cov-report=term-missing

lint:
	ruff check src tests scripts
	mypy src

format:
	ruff format src tests scripts

sim:
	python scripts/run_simulation.py

plot:
	python scripts/plot_all.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
