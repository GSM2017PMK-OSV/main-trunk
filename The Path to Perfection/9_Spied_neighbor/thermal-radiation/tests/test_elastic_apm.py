import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_elastic_apm_config_exists():
    assert (ROOT / "observability/elastic-apm/apm-server.yml").exists()


def test_elastic_apm_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/elastic-apm/apm-server.yml").read_text()
    )
    assert "apm-server" in data
    assert "output.elasticsearch" in data


def test_elastic_apm_port():
    data = yaml.safe_load(
        (ROOT / "observability/elastic-apm/apm-server.yml").read_text()
    )
    host = data["apm-server"]["host"]
    assert "8200" in host


def test_elastic_apm_setup_script():
    assert (ROOT / "scripts/setup_elastic_apm.py").exists()
