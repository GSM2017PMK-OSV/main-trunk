import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_honeycomb_config_exists():
    assert (ROOT / "observability/honeycomb/config.yaml").exists()


def test_honeycomb_config_valid():
    data = yaml.safe_load((ROOT / "observability/honeycomb/config.yaml").read_text())
    assert "exporter" in data
    assert "attributes" in data
    assert "sampling" in data


def ():
    data = yaml.safe_load((ROOT / "observability/honeycomb/config.yaml").read_text())
     = data["exporter"]["otlp"][""]
    assert "honeycomb.io" in 


def test_honeycomb_setup_script():
    assert (ROOT / "scripts/setup_honeycomb.py").exists()
