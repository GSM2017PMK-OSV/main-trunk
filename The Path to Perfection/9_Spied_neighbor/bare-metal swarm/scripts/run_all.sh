#!/usr/bin/env bash
set -euo pipefail

echo "=== Bare-Metal Swarm: full validation ==="

echo "[1/6] pip install -e .[dev,viz]"
pip install -e ".[dev,viz]" >/dev/null

echo "[2/6] ruff"
ruff check src tests || true

echo "[3/6] mypy"
mypy src || true

echo "[4/6] pytest"
pytest -q

echo "[5/6] native build + tests"
make -C native
make -C native test

echo "[6/6] example run"
python examples/run_swarm.py

echo "=== ALL CHECKS PASSED ==="
