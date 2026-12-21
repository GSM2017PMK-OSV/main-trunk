import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_helm_thanos_exists():
    base = ROOT / "observability/helm/thanos"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()


def test_helm_thanos_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/thanos/values.yaml").read_text()
    )
    assert "query" in data
    assert "store" in data
    assert "compactor" in data


def test_helm_thanos_chart_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/thanos/Chart.yaml").read_text()
    )
    assert data["apiVersion"] == "v2"


def test_helm_thanos_setup_script():
    assert (ROOT / "scripts/setup_helm_thanos.py").exists()
