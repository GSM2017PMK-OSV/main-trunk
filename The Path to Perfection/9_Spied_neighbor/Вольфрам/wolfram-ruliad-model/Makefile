.PHONY: install install-all install-rust install-jax test lint examples \
        bench cli quantum hyper docker-test docker-bench docker-web \
        notebooks web rust-build rust-test graphql auth-test ws-test \
        lean-build docs publish-test publish clean

install:
	pip install -e ".[dev,viz]"

install-all:
	pip install -e ".[all]"

install-rust:
	pip install maturin
	cd rust_ext && maturin develop --release

install-jax:
	pip install "jax>=0.4"

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/ examples/ web/ || true

examples:
	python examples/rule110.py
	python examples/simple_rewrite.py
	python examples/observer_demo.py
	python examples/quantum_skepticism.py
	python examples/hypercomputation_test.py

bench:
	python -m ruliad.cli benchmark --sizes 5 10 15 20 25

cli:
	python -m ruliad.cli --help

quantum:
	python -m ruliad.cli quantum --sizes 4 6 8

hyper:
	python -m ruliad.cli hypercomputation

notebooks:
	jupyter notebook notebooks/

web:
	python web/app.py

rust-build:
	cd rust_ext && maturin develop --release

rust-test:
	pytest tests/test_rust_ext.py -v

graphql:
	curl -X POST http://localhost:8000/graphql \
		-H "Content-Type: application/json" \
		-d '{"query": "{ rule110(width: 20, steps: 10) { width steps } }"}'

auth-test:
	pytest tests/test_auth.py -v

ws-test:
	pytest tests/test_ws.py -v

lean-build:
	cd lean && lake build || true

docs:
	mkdocs serve

publish-test:
	python -m build
	twine upload --repository testpypi dist/*

publish:
	python -m build
	twine upload dist/*

docker-test:
	docker-compose run --rm test

docker-bench:
	docker-compose run --rm benchmark

docker-web:
	docker-compose up web

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache build dist *.egg-info
