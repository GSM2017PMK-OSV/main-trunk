import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_thanos_compose_exists():
    assert (ROOT / "observability/thanos/docker-compose.yml").exists()


def test_thanos_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["prometheus", "thanos-sidecar", "thanos-query",
                "thanos-store", "thanos-compactor", "minio"]:
        assert svc in data["services"], f"Нет {svc}"


def test_thanos_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos/thanos.yml").read_text()
    )
    assert data["type"] == "S3"
    assert "config" in data


def test_thanos_setup_script():
    assert (ROOT / "scripts/setup_thanos.py").exists()
