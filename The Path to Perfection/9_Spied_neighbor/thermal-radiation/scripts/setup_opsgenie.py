#!/usr/bin/env python
"""Настройка Opsgenie."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/opsgenie/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Opsgenie на месте")
    if not os.environ.get("OPSGENIE_API_KEY"):
        ("⚠ OPSGENIE_API_KEY не задан")
    else:
        ("✓ OPSGENIE_API_KEY задан")
    ()
    ("Настройка в Opsgenie UI:")
    ("  1. Teams → thermal-radiation")
    ("  2. Schedules → thermal-radiation-primary")
    ("  3. Escalations → thermal-radiation-critical")
    ("  4.  → Prometheus, Grafana")


if __name__ == "__main__":
    check()
