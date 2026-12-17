.PHONY: install test demo clean

install:
	pip install -e ".[dev]"

test:
	pytest -v

demo:
	python examples/demo_single.py
	python examples/demo_swarm.py

clean:
	rm -rf .pytest_cache htmlcov .coverage dist build *.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
