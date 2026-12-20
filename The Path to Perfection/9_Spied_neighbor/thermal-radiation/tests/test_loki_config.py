import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_loki_config_exists():
    assert (ROOT / "observability/loki/loki.yml").exists()


def test_loki_valid_yaml():
    data = yaml.safe_load(
        (ROOT / "observability/loki/loki.yml").read_text()
    )
    assert "server" in data
    assert data["server"]["http_listen_port"] == 3100


def test_promtail_config_exists():
    assert (ROOT / "observability/loki/promtail.yml").exists()


def test_promtail_valid_yaml():
    data = yaml.safe_load(
        (ROOT / "observability/loki/promtail.yml").read_text()
    )
    assert "clients" in data
    assert "scrape_configs" in data


def test_loki_docker_compose_exists():
    assert (ROOT / "observability/loki/docker-compose.yml").exists()
