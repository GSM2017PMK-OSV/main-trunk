import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_agent_config_exists():
    assert (ROOT / "observability/prometheus-agent/prometheus.yml").exists()


def test_prometheus_agent_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus-agent/prometheus.yml").read_text()
    )
    assert "remote_write" in data
    assert "scrape_configs" in data


def test_prometheus_agent_has_queue():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus-agent/prometheus.yml").read_text()
    )
    rw = data["remote_write"][0]
    assert "queue_config" in rw


def test_prometheus_agent_setup_script():
    assert (ROOT / "scripts/setup_prometheus_agent.py").exists()
