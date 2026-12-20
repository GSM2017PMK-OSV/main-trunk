"""Настройка OpenTelemetry Collector Contrib."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/otel-contrib"
    assert (base / "collector.yml").exists()
    assert (base / "processors/filter.yml").exists()
    assert (base / "processors/attributes.yml").exists()
    assert (base / "processors/transform.yml").exists()
    assert (base / "processors/tail_sampling.yml").exists()
    print("✓ Конфигурация OTel Collector Contrib на месте")
    print()
    print("Запуск:")
    print("  docker run --rm -p 4317:4317 -p 4318:4318 -p 8889:8889 \\")
    print("    -v $(pwd)/observability/otel-contrib:/etc/otelcol-contrib \\")
    print("    otel/opentelemetry-collector-contrib:latest \\")
    print("    --config=/etc/otelcol-contrib/collector.yml")
    print()
    print("Проверка:")
    print("  http://localhost:13133/healthz")
    print("  http://localhost:55679/debug/servicez")
    print("  http://localhost:1777/debug/pprof/")


if __name__ == "__main__":
    check()
