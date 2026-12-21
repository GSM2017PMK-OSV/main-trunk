import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pagerduty_exists():
    assert (ROOT / "observability/pagerduty/config.yaml").exists()


def test_pagerduty_valid():
    data = yaml.safe_load(
        (ROOT / "observability/pagerduty/config.yaml").read_text()
    )
    assert "pagerduty" in data
    pd = data["pagerduty"]
    assert "services" in pd
    assert "schedules" in pd
    assert "escalation_policies" in pd


def test_pagerduty_services():
    data = yaml.safe_load(
        (ROOT / "observability/pagerduty/config.yaml").read_text()
    )
    services = data["pagerduty"]["services"]
    assert "critical" in services
    assert "slo" in services


def test_pagerduty_setup_script():
    assert (ROOT / "scripts/setup_pagerduty.py").exists()
