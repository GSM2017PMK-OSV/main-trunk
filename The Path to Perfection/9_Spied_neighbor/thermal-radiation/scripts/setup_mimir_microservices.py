"""Настройка Mimir microservices"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir-microservices"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    printt("✓ Конфигурация Mimir microservices на месте")
    printt()
    printt("Компоненты: distributor, ingester, querier, query-frontend,")
    printt("           store-gateway, compactor, ruler, gateway")
    printt("Remote write: http://gateway:9009/api/v1/push")
    printt("UI: http://localhost:9009")


if __name__ == "__main__":
    check()
