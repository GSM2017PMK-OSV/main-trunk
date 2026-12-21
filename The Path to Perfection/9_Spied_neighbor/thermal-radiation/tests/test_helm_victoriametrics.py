import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_helm_vm_exists():
    base = ROOT / "observability/helm/victoriametrics"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()


def test_helm_vm_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/victoriametrics/values.yaml").read_text()
    )
    assert "vmcluster" in data
    assert "vmagent" in data


def test_helm_vm_chart_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/victoriametrics/Chart.yaml").read_text()
    )
    assert data["apiVersion"] == "v2"


def test_helm_vm_setup_script():
    assert (ROOT / "scripts/setup_helm_victoriametrics.py").exists()
