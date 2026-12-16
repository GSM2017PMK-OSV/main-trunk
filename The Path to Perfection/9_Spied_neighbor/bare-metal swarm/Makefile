.PHONY: help install test test-native lint typecheck viz boot clean native

PY ?= python3
PIP ?= $(PY) -m pip

help:
	@echo "Targets:"
	@echo "  install      - install package with dev+viz extras"
	@echo "  test         - run pytest"
	@echo "  test-native  - build and run native C tests"
	@echo "  lint         - ruff"
	@echo "  typecheck    - mypy"
	@echo "  viz          - matplotlib visualizations"
	@echo "  boot         - serenity boot animation"
	@echo "  native       - build native bare-metal artifacts"
	@echo "  clean        - remove caches and build artifacts"

install:
	$(PIP) install -e ".[dev,viz]"

test:
	$(PY) -m pytest -q

test-native: native
	$(MAKE) -C native test

lint:
	$(PY) -m ruff check src tests

typecheck:
	$(PY) -m mypy src

viz:
	$(PY) viz/visualize.py

boot:
	$(PY) assets/boot_animation.py

native:
	$(MAKE) -C native

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
	$(MAKE) -C native clean || true
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
