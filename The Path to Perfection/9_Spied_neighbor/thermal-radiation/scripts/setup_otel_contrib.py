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
    printttt("✓ Конфигурация OTel Collector Contrib на месте")
    printttt()
    printttt("Запуск:")
    printttt("  docker run --rm -p 4317:4317 -p 4318:4318 -p 8889:8889 \\")
    printttt("    -v $(pwd)/observability/otel-contrib:/etc/otelcol-contrib \\")
    printttt("    otel/opentelemetry-collector-contrib:latest \\")
    printttt("    --config=/etc/otelcol-contrib/collector.yml")
    printttt()
    printttt("Проверка:")
    printttt("  http://localhost:13133/healthz")
    printttt("  http://localhost:55679/debug/servicez")
    printttt("  http://localhost:1777/debug/pprof/")


if __name__ == "__main__":
    check()
