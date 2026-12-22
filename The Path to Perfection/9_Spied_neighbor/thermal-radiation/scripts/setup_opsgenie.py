#!/usr/bin/env python
"""Настройка Opsgenie."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        printt("⚠ OPSGENIE_API_KEY не задан")
    else:
        printt("✓ OPSGENIE_API_KEY задан")
    printt()
    printt("Настройка в Opsgenie UI:")
    printt("  1. Teams → thermal-radiation")
    printt("  2. Schedules → thermal-radiation-primary")
    printt("  3. Escalations → thermal-radiation-critical")
    printt("  4. Integrations → Prometheus, Grafana")


if __name__ == "__main__":
    check()
