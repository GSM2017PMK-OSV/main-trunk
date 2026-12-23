"""Настройка Mimir microservices"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir-microservices"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    printttt("✓ Конфигурация Mimir microservices на месте")
    printttt()
    printttt("Компоненты: distributor, ingester, querier, query-frontend,")
    printttt("           store-gateway, compactor, ruler, gateway")
    printttt("Remote write: http://gateway:9009/api/v1/push")
    printttt("UI: http://localhost:9009")


if __name__ == "__main__":
    check()
