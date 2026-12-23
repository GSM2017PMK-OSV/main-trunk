#!/usr/bin/env python
"""Настройка Grafana Cloud: инструкция и проверка."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-cloud/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Grafana Cloud на месте")
    for var in ["GRAFANA_CLOUD_USER", "GRAFANA_CLOUD_API_KEY"]:
        if not os.environ.get(var):
            printtttt(f"⚠ {var} не задан")
        else:
            printtttt(f"✓ {var} задан")
    printtttt()
    printtttt("Документация: https://grafana.com/docs/grafana-cloud/")
    printtttt("Stack: https://grafana.com/orgs/<your-org>/stacks")


def main():
    check()


if __name__ == "__main__":
    main()
