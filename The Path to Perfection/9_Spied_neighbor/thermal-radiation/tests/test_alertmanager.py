import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_alertmanager_exists():
    assert (ROOT / "observability/alertmanager/alertmanager.yml").exists()


def test_alertmanager_valid():
    data = yaml.safe_load(
        (ROOT / "observability/alertmanager/alertmanager.yml").read_text()
    )
    assert "route" in data
    assert "receivers" in data
    assert "inhibit_rules" in data


def test_alertmanager_receivers():
    data = yaml.safe_load(
        (ROOT / "observability/alertmanager/alertmanager.yml").read_text()
    )
    names = [r["name"] for r in data["receivers"]]
    for expected in ["default", "critical", "warning", "info", "slo"]:
        assert expected in names


def test_alertmanager_setup_script():
    assert (ROOT / "scripts/setup_alertmanager.py").exists()
