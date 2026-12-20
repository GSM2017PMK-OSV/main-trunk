from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_tracing_script_exists():
    assert (ROOT / "src/thermal_radiation/tracing.py").exists()


def test_tracing_imports():
    from thermal_radiation import tracing
    assert hasattr(tracing, "setup_tracing")
    assert hasattr(tracing, "get_tracer")
    assert hasattr(tracing, "trace_planck")
    assert hasattr(tracing, "trace_inverse")


@pytest.mark.skipif(not _has_otel(), reason="OpenTelemetry не установлен")
def test_setup_tracing():
    from thermal_radiation import tracing
    provider = tracing.setup_tracing(
        service_name="test-service",
        endpoint="http://localhost:4317",
    )
    assert provider is not None


def _has_otel():
    try:
        import opentelemetry
        return True
    except ImportError:
        return False
