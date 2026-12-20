import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_signoz_compose_exists():
    assert (ROOT / "observability/signoz/docker-compose.yml").exists()


def test_signoz_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/signoz/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "signoz" in data["services"]
    assert "otel-collector" in data["services"]


def test_signoz_collector_valid():
    data = yaml.safe_load(
        (ROOT / "observability/signoz/otel-collector.yml").read_text()
    )
    assert "receivers" in data
    assert "exporters" in data
    assert "service" in data


def test_signoz_setup_script():
    assert (ROOT / "scripts/setup_signoz.py").exists()
