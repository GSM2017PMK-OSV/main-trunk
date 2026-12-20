import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sentry_performance_config():
    assert (ROOT / "observability/sentry-performance/config.yaml").exists()


def test_sentry_performance_valid():
    data = yaml.safe_load(
        (ROOT / "observability/sentry-performance/config.yaml").read_text()
    )
    assert "sentry" in data
    sentry = data["sentry"]
    assert "traces_sample_rate" in sentry
    assert "profiles_sample_rate" in sentry


def test_sentry_performance_alerts():
    data = yaml.safe_load(
        (ROOT / "observability/sentry-performance/config.yaml").read_text()
    )
    alerts = data["sentry"].get("alerts", [])
    assert len(alerts) >= 1


def test_sentry_performance_setup_script():
    assert (ROOT / "scripts/setup_sentry_performance.py").exists()
