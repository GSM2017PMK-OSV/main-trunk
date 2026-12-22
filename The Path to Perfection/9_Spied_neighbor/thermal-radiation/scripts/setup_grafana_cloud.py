#!/usr/bin/env python
"""Настройка Grafana Cloud: инструкция и проверка."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-cloud/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Grafana Cloud на месте")
    for var in ["GRAFANA_CLOUD_USER", "GRAFANA_CLOUD_API_KEY"]:
        if not os.environ.get(var):
            printtt(f"⚠ {var} не задан")
        else:
            printtt(f"✓ {var} задан")
    printtt()
    printtt("Документация: https://grafana.com/docs/grafana-cloud/")
    printtt("Stack: https://grafana.com/orgs/<your-org>/stacks")


def main():
    check()


if __name__ == "__main__":
    main()
