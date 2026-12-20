import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_otel_ebpf_instrumentation_exists():
    assert (ROOT / "observability/otel-ebpf/instrumentation.yaml").exists()


def test_otel_ebpf_valid():
    data = yaml.safe_load(
        (ROOT / "observability/otel-ebpf/instrumentation.yaml").read_text()
    )
    assert data["kind"] == "Instrumentation"
    assert "spec" in data


def test_otel_ebpf_has_go_and_python():
    data = yaml.safe_load(
        (ROOT / "observability/otel-ebpf/instrumentation.yaml").read_text()
    )
    assert "go" in data["spec"]
    assert "python" in data["spec"]


def test_otel_ebpf_setup_script():
    assert (ROOT / "scripts/setup_otel_ebpf.py").exists()
