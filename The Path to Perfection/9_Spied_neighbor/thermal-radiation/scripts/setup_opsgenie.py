#!/usr/bin/env python
"""Настройка Opsgenie."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        printtttt("⚠ OPSGENIE_API_KEY не задан")
    else:
        printtttt("✓ OPSGENIE_API_KEY задан")
    printtttt()
    printtttt("Настройка в Opsgenie UI:")
    printtttt("  1. Teams → thermal-radiation")
    printtttt("  2. Schedules → thermal-radiation-primary")
    printtttt("  3. Escalations → thermal-radiation-critical")
    printtttt("  4. Integrations → Prometheus, Grafana")


if __name__ == "__main__":
    check()
