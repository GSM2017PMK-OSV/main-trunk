import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_coroot_enterprise_compose():
    assert (ROOT / "observability/coroot-enterprise/docker-compose.yml").exists()


def test_coroot_enterprise_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/coroot-enterprise/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "coroot" in data["services"]


def test_coroot_enterprise_config():
    data = yaml.safe_load(
        (ROOT / "observability/coroot-enterprise/coroot.yaml").read_text()
    )
    assert "coroot" in data
    assert data["coroot"]["edition"] == "enterprise"
    assert data["coroot"]["ai"]["enabled"] is True


def test_coroot_enterprise_setup_script():
    assert (ROOT / "scripts/setup_coroot_enterprise.py").exists()
