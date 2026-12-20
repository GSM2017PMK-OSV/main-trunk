import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_highlight_compose_exists():
    assert (ROOT / "observability/highlight/docker-compose.yml").exists()


def test_highlight_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/highlight/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "backend" in data["services"]
    assert "frontend" in data["services"]


def test_highlight_setup_script():
    assert (ROOT / "scripts/setup_highlight.py").exists()
