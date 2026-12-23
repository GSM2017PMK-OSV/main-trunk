#!/usr/bin/env python
"""Настройка Grafana Alerting."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/grafana-alerting"
    assert (base / "config.yaml").exists()
    assert (base / "alert-rules.yaml").exists()
    ("✓ Конфигурация Grafana Alerting на месте")
    ()
    ("Контактные точки: Slack, PagerDuty, Telegram")
    ("Правила: API Down, High Error Rate")
    ("UI: http://localhost:3000/alerting")


if __name__ == "__main__":
    check()
