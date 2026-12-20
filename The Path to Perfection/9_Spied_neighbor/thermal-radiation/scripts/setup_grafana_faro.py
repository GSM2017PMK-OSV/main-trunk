"""Настройка Grafana Faro"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        print("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        print("✓ GRAFANA_CLOUD_FARO_URL задан")
    print()
    print("Установка:")
    print("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    print()
    print("Инициализация:")
    print("  initializeFaro({")
    print("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    print("      app: { name: 'thermal-radiation-web' },")
    print("  });")


if __name__ == "__main__":
    check()
