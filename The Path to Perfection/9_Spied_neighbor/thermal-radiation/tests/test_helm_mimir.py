import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_helm_mimir_exists():
    base = ROOT / "observability/helm/mimir"
    assert (base / "Chart.yaml").exists()
    assert (base / "values.yaml").exists()


def test_helm_mimir_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/mimir/values.yaml").read_text()
    )
    assert "mimir" in data
    assert "defaults" in data


def test_helm_mimir_chart_valid():
    data = yaml.safe_load(
        (ROOT / "observability/helm/mimir/Chart.yaml").read_text()
    )
    assert data["apiVersion"] == "v2"
    assert data["type"] == "application"


def test_helm_mimir_setup_script():
    assert (ROOT / "scripts/setup_helm_mimir.py").exists()
