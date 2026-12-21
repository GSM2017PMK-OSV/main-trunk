#!/usr/bin/env python
"""Настройка Opsgenie."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        print("⚠ OPSGENIE_API_KEY не задан")
    else:
        print("✓ OPSGENIE_API_KEY задан")
    print()
    print("Настройка в Opsgenie UI:")
    print("  1. Teams → thermal-radiation")
    print("  2. Schedules → thermal-radiation-primary")
    print("  3. Escalations → thermal-radiation-critical")
    print("  4. Integrations → Prometheus, Grafana")


if __name__ == "__main__":
    check()
