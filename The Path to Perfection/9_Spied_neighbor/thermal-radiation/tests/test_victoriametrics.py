import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_vm_compose_exists():
    assert (ROOT / "observability/victoriametrics/docker-compose.yml").exists()


def test_vm_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/victoriametrics/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "victoriametrics" in data["services"]


def test_vm_config_valid():
    data = yaml.safe_load(
        (ROOT / "observability/victoriametrics/vm.yml").read_text()
    )
    assert "storage" in data
    assert "http" in data


def test_vm_setup_script():
    assert (ROOT / "scripts/setup_victoriametrics.py").exists()
