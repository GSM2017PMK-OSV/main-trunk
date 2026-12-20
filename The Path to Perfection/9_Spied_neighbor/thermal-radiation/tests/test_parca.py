import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_parca_compose_exists():
    assert (ROOT / "observability/parca/docker-compose.yml").exists()


def test_parca_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/parca/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "parca" in data["services"]
    assert "parca-agent" in data["services"]


def test_parca_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/parca/parca.yml").read_text()
    )
    assert "object_storage" in data
    assert "scrape_configs" in data


def test_parca_setup_script():
    assert (ROOT / "scripts/setup_parca.py").exists()
