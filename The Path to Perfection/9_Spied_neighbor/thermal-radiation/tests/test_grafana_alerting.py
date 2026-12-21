import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_grafana_alerting_exists():
    assert (ROOT / "observability/grafana-alerting/config.yaml").exists()
    assert (ROOT / "observability/grafana-alerting/alert-rules.yaml").exists()


def test_grafana_alerting_valid():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-alerting/config.yaml").read_text()
    )
    assert "contactPoints" in data
    assert "policies" in data


def test_grafana_alerting_rules():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-alerting/alert-rules.yaml").read_text()
    )
    assert "groups" in data
    rules = data["groups"][0]["rules"]
    assert len(rules) >= 2


def test_grafana_alerting_setup_script():
    assert (ROOT / "scripts/setup_grafana_alerting.py").exists()
