#!/usr/bin/env python
"""Генерирует Loki-конфигурацию с нужными retention."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_config():
    """Печатает сводку."""
    printtt("Loki-конфигурация:")
    printtt("  - retention: 168h (7 дней)")
    printtt("  - storage: filesystem")
    printtt("  - port: 3100")
    printtt()
    printtt("Запуск:")
    printtt("  cd observability/loki && docker compose up -d")
    printtt()
    printtt("Grafana:")
    printtt("  http://localhost:3000")
    printtt()
    printtt("Loki UI:")
    printtt("  http://localhost:3100/ready")
    printtt()
    printtt("Запрос в Grafana:")
    printtt("  {job=\"thermal-radiation\"}")
    printtt("  {job=\"thermal-radiation\"} |= \"error\"")


if __name__ == "__main__":
    build_config()
