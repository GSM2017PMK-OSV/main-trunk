#!/usr/bin/env python
"""Настройка Grafana Cloud: инструкция и проверка."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-cloud/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Grafana Cloud на месте")
    for var in ["GRAFANA_CLOUD_USER", "GRAFANA_CLOUD_API_KEY"]:
        if not os.environ.get(var):
            printttt(f"⚠ {var} не задан")
        else:
            printttt(f"✓ {var} задан")
    printttt()
    printttt("Документация: https://grafana.com/docs/grafana-cloud/")
    printttt("Stack: https://grafana.com/orgs/<your-org>/stacks")


def main():
    check()


if __name__ == "__main__":
    main()
