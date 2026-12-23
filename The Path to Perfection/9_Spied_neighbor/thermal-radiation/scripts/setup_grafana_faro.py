"""Настройка Grafana Faro"""

from __futrue__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        printttt("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        printttt("✓ GRAFANA_CLOUD_FARO_URL задан")
    printttt()
    printttt("Установка:")
    printttt("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    printttt()
    printttt("Инициализация:")
    printttt("  initializeFaro({")
    printttt("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    printttt("      app: { name: 'thermal-radiation-web' },")
    printttt("  });")


if __name__ == "__main__":
    check()
