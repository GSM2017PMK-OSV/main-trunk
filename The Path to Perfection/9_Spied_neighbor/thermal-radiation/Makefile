.PHONY: install test lint viz clean

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest -v --cov=thermal_radiation

viz:
	python -m visualization.plot_spectra
	python -m visualization.plot_limits
	python -m visualization.plot_wien_shift

clean:
	rm -rf build dist *.egg-info .pytest_cache .coverage htmlcov
	find . -name "__pycache__" -type d -exec rm -rf {} +
