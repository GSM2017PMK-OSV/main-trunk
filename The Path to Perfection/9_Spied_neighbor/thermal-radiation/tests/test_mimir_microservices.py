import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mimir_microservices_compose():
    assert (ROOT / "observability/mimir-microservices/docker-compose.yml").exists()


def test_mimir_microservices_valid():
    data = yaml.safe_load((ROOT / "observability/mimir-microservices/docker-compose.yml").read_text())
    assert "services" in data
    for svc in [
        "distributor",
        "ingester",
        "querier",
        "query-frontend",
        "store-gateway",
        "compactor",
        "ruler",
        "gateway",
    ]:
        assert svc in data["services"]


def test_mimir_microservices_setup_script():
    assert (ROOT / "scripts/setup_mimir_microservices.py").exists()
