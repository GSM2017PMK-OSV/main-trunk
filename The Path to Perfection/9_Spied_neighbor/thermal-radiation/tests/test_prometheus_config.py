import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus/prometheus.yml").read_text()
    )
    assert "scrape_configs" in data
    assert len(data["scrape_configs"]) >= 1


def test_alerts_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus/alerts.yml").read_text()
    )
    assert "groups" in data
    assert len(data["groups"]) >= 1
    for group in data["groups"]:
        assert "rules" in group
        for rule in group["rules"]:
            assert "alert" in rule
            assert "expr" in rule


def test_alerts_have_severity():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus/alerts.yml").read_text()
    )
    for group in data["groups"]:
        for rule in group["rules"]:
            assert "severity" in rule["labels"]
