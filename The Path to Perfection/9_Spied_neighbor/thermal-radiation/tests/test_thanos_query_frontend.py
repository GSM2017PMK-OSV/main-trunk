import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_thanos_qf_compose():
    assert (ROOT / "observability/thanos-query-frontend/docker-compose.yml").exists()


def test_thanos_qf_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-query-frontend/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "thanos-query-frontend" in data["services"]
    assert "thanos-query-cache" in data["services"]


def test_thanos_qf_config():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-query-frontend/thanos-query-frontend.yml").read_text()
    )
    assert data["type"] == "INMEMORY"
    assert "split_queries" in data


def test_thanos_qf_setup_script():
    assert (ROOT / "scripts/setup_thanos_query_frontend.py").exists()
