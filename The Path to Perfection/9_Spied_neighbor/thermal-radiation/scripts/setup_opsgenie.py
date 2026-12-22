#!/usr/bin/env python
"""Настройка Opsgenie."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        printtt("⚠ OPSGENIE_API_KEY не задан")
    else:
        printtt("✓ OPSGENIE_API_KEY задан")
    printtt()
    printtt("Настройка в Opsgenie UI:")
    printtt("  1. Teams → thermal-radiation")
    printtt("  2. Schedules → thermal-radiation-primary")
    printtt("  3. Escalations → thermal-radiation-critical")
    printtt("  4. Integrations → Prometheus, Grafana")


if __name__ == "__main__":
    check()
