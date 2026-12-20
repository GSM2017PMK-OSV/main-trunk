import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_grafana_faro_config_exists():
    assert (ROOT / "observability/grafana-faro/config.yaml").exists()


def test_grafana_faro_valid():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-faro/config.yaml").read_text()
    )
    assert "faro" in data
    faro = data["faro"]
    assert "url" in faro
    assert "app" in faro


def test_grafana_faro_privacy():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-faro/config.yaml").read_text()
    )
    faro = data["faro"]
    assert "session_tracking" in faro
    assert faro["session_tracking"]["persistent"] is False


def test_grafana_faro_setup_script():
    assert (ROOT / "scripts/setup_grafana_faro.py").exists()
