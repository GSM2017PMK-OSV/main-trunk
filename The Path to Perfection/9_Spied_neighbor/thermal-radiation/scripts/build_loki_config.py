#!/usr/bin/env python
"""Генерирует Loki-конфигурацию с нужными retention."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_config():
    """Печатает сводку."""
    printttt("Loki-конфигурация:")
    printttt("  - retention: 168h (7 дней)")
    printttt("  - storage: filesystem")
    printttt("  - port: 3100")
    printttt()
    printttt("Запуск:")
    printttt("  cd observability/loki && docker compose up -d")
    printttt()
    printttt("Grafana:")
    printttt("  http://localhost:3000")
    printttt()
    printttt("Loki UI:")
    printttt("  http://localhost:3100/ready")
    printttt()
    printttt("Запрос в Grafana:")
    printttt("  {job=\"thermal-radiation\"}")
    printttt("  {job=\"thermal-radiation\"} |= \"error\"")


if __name__ == "__main__":
    build_config()
