import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_openreplay_compose_exists():
    assert (ROOT / "observability/openreplay/docker-compose.yml").exists()


def test_openreplay_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/openreplay/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["postgres", "clickhouse", "redis", "minio", "openreplay", "frontend"]:
        assert svc in data["services"], f"Нет сервиса {svc}"


def test_openreplay_env_example():
    assert (ROOT / "observability/openreplay/common.env.example").exists()


def test_openreplay_setup_script():
    assert (ROOT / "scripts/setup_openreplay.py").exists()
