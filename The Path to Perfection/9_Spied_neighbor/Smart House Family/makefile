.PHONY: install test cov run docker-build docker-up clean demo api

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

cov:
	pytest tests/ --cov=src --cov=api --cov-report=term-missing --cov-report=html

demo:
	python examples/build_house_demo.py
	python examples/full_concrete_cycle_demo.py

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -t smart-house-family

docker-up:
	docker compose up --build

clean:
	rm -rf outputs/ __pycache__/ .pytest_cache/ htmlcov/ *.png *.html
