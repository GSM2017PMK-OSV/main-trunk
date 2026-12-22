"""Настройка Mimir microservices"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir-microservices"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    printtt("✓ Конфигурация Mimir microservices на месте")
    printtt()
    printtt("Компоненты: distributor, ingester, querier, query-frontend,")
    printtt("           store-gateway, compactor, ruler, gateway")
    printtt("Remote write: http://gateway:9009/api/v1/push")
    printtt("UI: http://localhost:9009")


if __name__ == "__main__":
    check()
