import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_operator_exists():
    base = ROOT / "observability/prometheus-operator"
    assert (base / "prometheus.yaml").exists()
    assert (base / "servicemonitor.yaml").exists()
    assert (base / "prometheusrule.yaml").exists()


def test_prometheus_operator_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus-operator/prometheus.yaml").read_text()
    )
    assert data["kind"] == "Prometheus"
    assert data["apiVersion"] == "monitoring.coreos.com/v1"


def test_servicemonitor_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus-operator/servicemonitor.yaml").read_text()
    )
    assert data["kind"] == "ServiceMonitor"


def test_prometheusrule_valid():
    data = yaml.safe_load(
        (ROOT / "observability/prometheus-operator/prometheusrule.yaml").read_text()
    )
    assert data["kind"] == "PrometheusRule"
    assert "groups" in data["spec"]


def test_prometheus_operator_setup_script():
    assert (ROOT / "scripts/setup_prometheus_operator.py").exists()
