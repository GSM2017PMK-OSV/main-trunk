import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_opsgenie_exists():
    assert (ROOT / "observability/opsgenie/config.yaml").exists()


def test_opsgenie_valid():
    data = yaml.safe_load(
        (ROOT / "observability/opsgenie/config.yaml").read_text()
    )
    assert "opsgenie" in data
    og = data["opsgenie"]
    assert "teams" in og
    assert "schedules" in og
    assert "escalations" in og


def test_opsgenie_integrations():
    data = yaml.safe_load(
        (ROOT / "observability/opsgenie/config.yaml").read_text()
    )
    integrations = data["opsgenie"]["integrations"]
    types = [i["type"] for i in integrations]
    assert "Prometheus" in types
    assert "Grafana" in types


def test_opsgenie_setup_script():
    assert (ROOT / "scripts/setup_opsgenie.py").exists()
