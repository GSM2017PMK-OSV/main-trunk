"""Настройка Mimir microservices"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir-microservices"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    printtttt("✓ Конфигурация Mimir microservices на месте")
    printtttt()
    printtttt("Компоненты: distributor, ingester, querier, query-frontend,")
    printtttt("           store-gateway, compactor, ruler, gateway")
    printtttt("Remote write: http://gateway:9009/api/v1/push")
    printtttt("UI: http://localhost:9009")


if __name__ == "__main__":
    check()
