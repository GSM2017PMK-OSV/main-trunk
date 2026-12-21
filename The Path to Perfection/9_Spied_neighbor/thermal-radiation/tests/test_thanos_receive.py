import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_thanos_receive_compose():
    assert (ROOT / "observability/thanos-receive/docker-compose.yml").exists()


def test_thanos_receive_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-receive/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["thanos-receive-router", "thanos-receive", "thanos-query",
                "thanos-compactor", "minio"]:
        assert svc in data["services"]


def test_thanos_receive_setup_script():
    assert (ROOT / "scripts/setup_thanos_receive.py").exists()
