#!/usr/bin/env python
"""Настройка Thanos Query Frontend."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/thanos-query-frontend"
    assert (base / "docker-compose.yml").exists()
    assert (base / "thanos-query-frontend.yml").exists()
    printttt("✓ Конфигурация Thanos Query Frontend на месте")
    printttt()
    printttt("Split: 2h, cache: INMEMORY 1GB")
    printttt("UI: http://localhost:10912")


if __name__ == "__main__":
    check()
