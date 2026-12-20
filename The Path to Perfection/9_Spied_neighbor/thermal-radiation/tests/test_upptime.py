import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_upptime_config_exists():
    assert (ROOT / ".upptimerc.yml").exists()


def test_upptime_valid_yaml():
    data = yaml.safe_load((ROOT / ".upptimerc.yml").read_text())
    assert "sites" in data
    assert len(data["sites"]) >= 5


def test_upptime_sites_urls():
    data = yaml.safe_load((ROOT / ".upptimerc.yml").read_text())
    for site in data["sites"]:
        assert "name" in site
        assert "url" in site
        assert site["url"].startswith("http")
        assert "expectedStatusCodes" in site


def test_upptime_workflow_exists():
    assert (ROOT / ".github/workflows/upptime.yml").exists()
