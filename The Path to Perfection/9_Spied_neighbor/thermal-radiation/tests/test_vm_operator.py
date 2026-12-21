import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_vm_operator_exists():
    assert (ROOT / "observability/vm-operator/vm-operator.yaml").exists()


def test_vm_operator_valid():
    docs = list(
        yaml.safe_load_all(
            (ROOT / "observability/vm-operator/vm-operator.yaml").read_text()
        )
    )
    assert len(docs) >= 2
    assert any(d.get("kind") == "Deployment" for d in docs)
    assert any(d.get("kind") == "Namespace" for d in docs)


def test_vm_operator_setup_script():
    assert (ROOT / "scripts/setup_vm_operator.py").exists()
