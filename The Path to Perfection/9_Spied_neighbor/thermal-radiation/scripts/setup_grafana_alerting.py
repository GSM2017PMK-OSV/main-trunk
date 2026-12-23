#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    printtttt("✓ Конфигурация Grafana Alerting на месте")
    printtttt()
    printtttt("Контактные точки: Slack, PagerDuty, Telegram")
    printtttt("Правила: API Down, High Error Rate")
    printtttt("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
