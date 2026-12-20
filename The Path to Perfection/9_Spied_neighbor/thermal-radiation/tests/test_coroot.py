import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_coroot_compose_exists():
    assert (ROOT / "observability/coroot/docker-compose.yml").exists()


def test_coroot_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/coroot/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["coroot", "node-agent", "cluster-agent"]:
        assert svc in data["services"]


def test_coroot_setup_script():
    assert (ROOT / "scripts/setup_coroot.py").exists()
