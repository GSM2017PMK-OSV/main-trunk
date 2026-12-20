import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_deepflow_enterprise_compose():
    assert (ROOT / "observability/deepflow-enterprise/docker-compose.yml").exists()


def test_deepflow_enterprise_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/deepflow-enterprise/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "deepflow-server" in data["services"]


def test_deepflow_enterprise_config():
    data = yaml.safe_load(
        (ROOT / "observability/deepflow-enterprise/deepflow.yaml").read_text()
    )
    assert "deepflow" in data
    assert data["deepflow"]["edition"] == "enterprise"


def test_deepflow_enterprise_setup_script():
    assert (ROOT / "scripts/setup_deepflow_enterprise.py").exists()
