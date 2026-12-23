#!/usr/bin/env python
"""Генерирует Loki-конфигурацию с нужными retention."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_config():
    """Печатает сводку."""
    ("Loki-конфигурация:")
    ("  - retention: 168h (7 дней)")
    ("  - storage: filesystem")
    ("  - port: 3100")
    ()
    ("Запуск:")
    ("  cd observability/loki && docker compose up -d")
    ()
    ("Grafana:")
    ("  http://localhost:3000")
    ()
    ("Loki UI:")
    ("  http://localhost:3100/ready")
    ()
    ("Запрос в Grafana:")
    ('  {job="thermal-radiation"}')
    ('  {job="thermal-radiation"} |= "error"')


if __name__ == "__main__":
    build_config()
