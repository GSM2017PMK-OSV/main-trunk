"""Настройка Grafana Faro"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        printtt("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        printtt("✓ GRAFANA_CLOUD_FARO_URL задан")
    printtt()
    printtt("Установка:")
    printtt("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    printtt()
    printtt("Инициализация:")
    printtt("  initializeFaro({")
    printtt("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    printtt("      app: { name: 'thermal-radiation-web' },")
    printtt("  });")


if __name__ == "__main__":
    check()
