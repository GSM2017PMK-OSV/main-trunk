import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_beyla_config_exists():
    assert (ROOT / "observability/beyla/config.yaml").exists()


def test_beyla_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/beyla/config.yaml").read_text()
    )
    assert "beyla" in data
    beyla = data["beyla"]
    assert "open_port" in beyla
    assert "prometheus" in beyla
    assert "otlp" in beyla


def test_beyla_compose_exists():
    assert (ROOT / "observability/beyla/docker-compose.yml").exists()


def test_beyla_setup_script():
    assert (ROOT / "scripts/setup_beyla.py").exists()
