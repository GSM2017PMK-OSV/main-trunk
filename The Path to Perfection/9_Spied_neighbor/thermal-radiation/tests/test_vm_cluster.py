import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_vm_cluster_compose():
    assert (ROOT / "observability/vm-cluster/docker-compose.yml").exists()


def test_vm_cluster_valid():
    data = yaml.safe_load(
        (ROOT / "observability/vm-cluster/docker-compose.yml").read_text()
    )
    assert "services" in data
    for svc in ["vmstorage-1", "vmstorage-2", "vmstorage-3",
                "vminsert", "vmselect", "vmagent"]:
        assert svc in data["services"]


def test_vm_cluster_setup_script():
    assert (ROOT / "scripts/setup_vm_cluster.py").exists()
