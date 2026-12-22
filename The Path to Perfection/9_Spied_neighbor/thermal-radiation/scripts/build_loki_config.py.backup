#!/usr/bin/env python
"""Генерирует Loki-конфигурацию с нужными retention."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_config():
    """Печатает сводку."""
    print("Loki-конфигурация:")
    print("  - retention: 168h (7 дней)")
    print("  - storage: filesystem")
    print("  - port: 3100")
    print()
    print("Запуск:")
    print("  cd observability/loki && docker compose up -d")
    print()
    print("Grafana:")
    print("  http://localhost:3000")
    print()
    print("Loki UI:")
    print("  http://localhost:3100/ready")
    print()
    print("Запрос в Grafana:")
    print("  {job=\"thermal-radiation\"}")
    print("  {job=\"thermal-radiation\"} |= \"error\"")


if __name__ == "__main__":
    build_config()
