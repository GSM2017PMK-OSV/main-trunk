.PHONY: install test demo lint clean

install:
	pip install -r requirements.txt
	pip install -e ".[dev]"

test:
	pytest -q

demo:
	python scripts/run_demo.py

lint:
	pre-commit run --all-files

clean:
	rm -rf outputs .pytest_cache .coverage htmlcov build dist *.egg-info
