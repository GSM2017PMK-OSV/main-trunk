"""Настройка Grafana Faro"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/grafana-faro/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Grafana Faro на месте")
    if not os.environ.get("GRAFANA_CLOUD_FARO_URL"):
        ("⚠ GRAFANA_CLOUD_FARO_URL не задан")
    else:
        ("✓ GRAFANA_CLOUD_FARO_URL задан")
    ()
    ("Установка:")
    ("  npm i @grafana/faro-web-sdk @grafana/faro-web-tracing")
    ()
    ("Инициализация:")
    ("  initializeFaro({")
    ("      url: 'YOUR_GRAFANA_CLOUD_FARO_URL',")
    ("      app: { name: 'thermal-radiation-web' },")
    ("  });")


if __name__ == "__main__":
    check()
