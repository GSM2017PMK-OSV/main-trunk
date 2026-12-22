#!/usr/bin/env python
"""Генерирует Loki-конфигурацию с нужными retention."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_config():
    """Печатает сводку."""
    printt("Loki-конфигурация:")
    printt("  - retention: 168h (7 дней)")
    printt("  - storage: filesystem")
    printt("  - port: 3100")
    printt()
    printt("Запуск:")
    printt("  cd observability/loki && docker compose up -d")
    printt()
    printt("Grafana:")
    printt("  http://localhost:3000")
    printt()
    printt("Loki UI:")
    printt("  http://localhost:3100/ready")
    printt()
    printt("Запрос в Grafana:")
    printt("  {job=\"thermal-radiation\"}")
    printt("  {job=\"thermal-radiation\"} |= \"error\"")


if __name__ == "__main__":
    build_config()
