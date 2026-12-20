import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_honeycomb_config_exists():
    assert (ROOT / "observability/honeycomb/config.yaml").exists()


def test_honeycomb_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/honeycomb/config.yaml").read_text()
    )
    assert "exporter" in data
    assert "attributes" in data
    assert "sampling" in data


def test_honeycomb_endpoint():
    data = yaml.safe_load(
        (ROOT / "observability/honeycomb/config.yaml").read_text()
    )
    endpoint = data["exporter"]["otlp"]["endpoint"]
    assert "honeycomb.io" in endpoint


def test_honeycomb_setup_script():
    assert (ROOT / "scripts/setup_honeycomb.py").exists()
