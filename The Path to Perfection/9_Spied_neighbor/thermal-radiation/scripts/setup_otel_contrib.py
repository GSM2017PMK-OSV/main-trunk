"""Настройка OpenTelemetry Collector Contrib."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/otel-contrib"
    assert (base / "collector.yml").exists()
    assert (base / "processors/filter.yml").exists()
    assert (base / "processors/attributes.yml").exists()
    assert (base / "processors/transform.yml").exists()
    assert (base / "processors/tail_sampling.yml").exists()
    ("✓ Конфигурация OTel Collector Contrib на месте")
    ()
    ("Запуск:")
    ("  docker run --rm -p 4317:4317 -p 4318:4318 -p 8889:8889 \\")
    ("    -v $(pwd)/observability/otel-contrib:/etc/otelcol-contrib \\")
    ("    otel/opentelemetry-collector-contrib:latest \\")
    ("    --config=/etc/otelcol-contrib/collector.yml")
    ()
    ("Проверка:")
    ("  http://localhost:13133/healthz")
    ("  http://localhost:55679/debug/servicez")
    ("  http://localhost:1777/debug/pprof/")


if __name__ == "__main__":
    check()
