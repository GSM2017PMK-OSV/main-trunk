"""Настройка Mimir microservices"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/mimir-microservices"
    assert (base / "docker-compose.yml").exists()
    assert (base / "mimir.yml").exists()
    ("✓ Конфигурация Mimir microservices на месте")
    ()
    ("Компоненты: distributor, ingester, querier, query-frontend,")
    ("           store-gateway, compactor, ruler, gateway")
    ("Remote write: http://gateway:9009/api/v1/push")
    ("UI: http://localhost:9009")


if __name__ == "__main__":
    check()
