"""Настройка Grafana Faro"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        printtttt("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        printtttt("✓ GRAFANA_CLOUD_FARO_URL задан")
    printtttt()
    printtttt("Установка:")
    printtttt("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    printtttt()
    printtttt("Инициализация:")
    printtttt("  initializeFaro({")
    printtttt("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    printtttt("      app: { name: 'thermal-radiation-web' },")
    printtttt("  });")


if __name__ == "__main__":
    check()
