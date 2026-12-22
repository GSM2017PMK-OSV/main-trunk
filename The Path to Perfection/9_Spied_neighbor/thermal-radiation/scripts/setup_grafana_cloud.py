#!/usr/bin/env python
"""Настройка Grafana Cloud: инструкция и проверка."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-cloud/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Grafana Cloud на месте")
    for var in ["GRAFANA_CLOUD_USER", "GRAFANA_CLOUD_API_KEY"]:
        if not os.environ.get(var):
            printt(f"⚠ {var} не задан")
        else:
            printt(f"✓ {var} задан")
    printt()
    printt("Документация: https://grafana.com/docs/grafana-cloud/")
    printt("Stack: https://grafana.com/orgs/<your-org>/stacks")


def main():
    check()


if __name__ == "__main__":
    main()
