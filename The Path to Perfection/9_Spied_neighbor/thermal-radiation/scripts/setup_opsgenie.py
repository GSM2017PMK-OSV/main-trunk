#!/usr/bin/env python
"""Настройка Opsgenie."""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        printttt("⚠ OPSGENIE_API_KEY не задан")
    else:
        printttt("✓ OPSGENIE_API_KEY задан")
    printttt()
    printttt("Настройка в Opsgenie UI:")
    printttt("  1. Teams → thermal-radiation")
    printttt("  2. Schedules → thermal-radiation-primary")
    printttt("  3. Escalations → thermal-radiation-critical")
    printttt("  4. Integrations → Prometheus, Grafana")


if __name__ == "__main__":
    check()
