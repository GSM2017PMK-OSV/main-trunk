import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_posthog_compose_exists():
    assert (ROOT / "observability/posthog/docker-compose.yml").exists()


def test_posthog_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/posthog/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "posthog" in data["services"]
    assert "postgres" in data["services"]
    assert "redis" in data["services"]


def test_posthog_setup_script():
    assert (ROOT / "scripts/setup_posthog.py").exists()
