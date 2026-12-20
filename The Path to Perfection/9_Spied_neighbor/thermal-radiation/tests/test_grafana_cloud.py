import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_grafana_cloud_config_exists():
    assert (ROOT / "observability/grafana-cloud/config.yaml").exists()


def test_grafana_cloud_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-cloud/config.yaml").read_text()
    )
    assert "prometheus" in data
    assert "loki" in data
    assert "tempo" in data


def test_grafana_cloud_urls():
    data = yaml.safe_load(
        (ROOT / "observability/grafana-cloud/config.yaml").read_text()
    )
    assert "grafana.net" in data["prometheus"]["remote_write_url"]
    assert "grafana.net" in data["loki"]["url"]


def test_grafana_cloud_setup_script():
    assert (ROOT / "scripts/setup_grafana_cloud.py").exists()
