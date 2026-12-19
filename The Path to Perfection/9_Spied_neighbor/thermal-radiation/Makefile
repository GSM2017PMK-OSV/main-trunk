.PHONY: install test lint format coverage viz bench docker docs clean

install:
	pip install -r requirements.txt
	pip install -e .
	pre-commit install

test:
	pytest -v

coverage:
	pytest --cov=thermal_radiation --cov-report=html --cov-report=term

lint:
	ruff check src tests visualization

format:
	ruff format src tests visualization

viz:
	python -m visualization.plot_spectra
	python -m visualization.plot_limits
	python -m visualization.plot_wien_shift

bench:
	python benchmarks/bench_planck.py

docker:
	docker compose up --build

docs:
	sphinx-build -b html docs docs/_build

clean:
	rm -rf build dist *.egg-info .pytest_cache .coverage htmlcov docs/_build
	find . -name "__pycache__" -type d -exec rm -rf {} +
