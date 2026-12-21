import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_thanos_agent_compose():
    assert (ROOT / "observability/thanos-agent/docker-compose.yml").exists()


def test_thanos_agent_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-agent/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["thanos-receive", "prometheus-agent", "thanos-query", "minio"]:
        assert svc in data["services"]


def test_thanos_agent_remote_write():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-agent/prometheus-agent.yml").read_text()
    )
    assert "remote_write" in data
    rw = data["remote_write"][0]
    assert "thanos-receive" in rw["url"]


def test_thanos_agent_setup_script():
    assert (ROOT / "scripts/setup_thanos_agent.py").exists()
