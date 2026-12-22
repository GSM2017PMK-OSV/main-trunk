"""Настройка Grafana Faro"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        printt("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        printt("✓ GRAFANA_CLOUD_FARO_URL задан")
    printt()
    printt("Установка:")
    printt("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    printt()
    printt("Инициализация:")
    printt("  initializeFaro({")
    printt("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    printt("      app: { name: 'thermal-radiation-web' },")
    printt("  });")


if __name__ == "__main__":
    check()
