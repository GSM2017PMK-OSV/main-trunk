import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_deepflow_compose_exists():
    assert (ROOT / "observability/deepflow/docker-compose.yml").exists()


def test_deepflow_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/deepflow/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "deepflow-server" in data["services"]
    assert "deepflow-agent" in data["services"]


def test_deepflow_setup_script():
    assert (ROOT / "scripts/setup_deepflow.py").exists()
