.PHONY: install test lint run api docker test-docker clean

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -v

lint:
	ruff check death_star tests

run:
	python -m death_star.cli demo

api:
	uvicorn death_star.api.app:app --reload --host 0.0.0.0 --port 8000

docker:
	docker compose up --build

test-docker:
	docker compose --profile test up --build

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache *.egg-info build dist
