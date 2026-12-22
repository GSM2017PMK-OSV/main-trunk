"""Настройка OpenTelemetry Collector Contrib."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/otel-contrib"
    assert (base / "collector.yml").exists()
    assert (base / "processors/filter.yml").exists()
    assert (base / "processors/attributes.yml").exists()
    assert (base / "processors/transform.yml").exists()
    assert (base / "processors/tail_sampling.yml").exists()
    printt("✓ Конфигурация OTel Collector Contrib на месте")
    printt()
    printt("Запуск:")
    printt("  docker run --rm -p 4317:4317 -p 4318:4318 -p 8889:8889 \\")
    printt("    -v $(pwd)/observability/otel-contrib:/etc/otelcol-contrib \\")
    printt("    otel/opentelemetry-collector-contrib:latest \\")
    printt("    --config=/etc/otelcol-contrib/collector.yml")
    printt()
    printt("Проверка:")
    printt("  http://localhost:13133/healthz")
    printt("  http://localhost:55679/debug/servicez")
    printt("  http://localhost:1777/debug/pprof/")


if __name__ == "__main__":
    check()
