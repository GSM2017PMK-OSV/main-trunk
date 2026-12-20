import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_otel_contrib_config_exists():
    assert (ROOT / "observability/otel-contrib/collector.yml").exists()


def test_otel_contrib_valid():
    data = yaml.safe_load(
        (ROOT / "observability/otel-contrib/collector.yml").read_text()
    )
    assert "receivers" in data
    assert "processors" in data
    assert "exporters" in data
    assert "service" in data


def test_otel_contrib_processors():
    data = yaml.safe_load(
        (ROOT / "observability/otel-contrib/collector.yml").read_text()
    )
    procs = data["processors"]
    for proc in ["memory_limiter", "batch", "resource", "attributes",
                 "filter", "transform", "tail_sampling"]:
        assert proc in procs, f"Нет процессора {proc}"


def test_otel_contrib_tail_sampling():
    data = yaml.safe_load(
        (ROOT / "observability/otel-contrib/collector.yml").read_text()
    )
    ts = data["processors"]["tail_sampling"]
    assert "policies" in ts
    assert len(ts["policies"]) >= 3


def test_otel_contrib_setup_script():
    assert (ROOT / "scripts/setup_otel_contrib.py").exists()
