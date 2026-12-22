#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    printt("✓ Конфигурация Grafana Alerting на месте")
    printt()
    printt("Контактные точки: Slack, PagerDuty, Telegram")
    printt("Правила: API Down, High Error Rate")
    printt("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
