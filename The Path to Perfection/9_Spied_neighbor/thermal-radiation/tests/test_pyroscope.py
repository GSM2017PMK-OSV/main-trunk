import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pyroscope_compose_exists():
    assert (ROOT / "observability/pyroscope/docker-compose.yml").exists()


def test_pyroscope_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/pyroscope/pyroscope.yml").read_text()
    )
    assert "server" in data
    assert data["server"]["http_listen_port"] == 4040
    assert "storage" in data


def test_pyroscope_setup_script():
    assert (ROOT / "scripts/setup_pyroscope.py").exists()
