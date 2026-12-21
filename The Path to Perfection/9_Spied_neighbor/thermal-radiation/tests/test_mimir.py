import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mimir_compose_exists():
    assert (ROOT / "observability/mimir/docker-compose.yml").exists()


def test_mimir_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/mimir/mimir.yml").read_text()
    )
    assert "server" in data
    assert data["server"]["http_listen_port"] == 9009
    assert "limits" in data


def test_mimir_retention():
    data = yaml.safe_load(
        (ROOT / "observability/mimir/mimir.yml").read_text()
    )
    assert "compactor_blocks_retention_period" in data["limits"]


def test_mimir_setup_script():
    assert (ROOT / "scripts/setup_mimir.py").exists()
