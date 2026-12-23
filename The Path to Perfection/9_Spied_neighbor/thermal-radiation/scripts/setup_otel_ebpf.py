#!/usr/bin/env python
"""Настройка OpenTelemetry eBPF auto-instrumentation."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/otel-ebpf/instrumentation.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация OTel eBPF на месте")
    ()
    ("Применение (Kubernetes):")
    ("  kubectl apply -f observability/otel-ebpf/instrumentation.yaml")
    ()
    ("Аннотации для пода:")
    ("  instrumentation.opentelemetry.io/inject-go: 'true'")
    ("  instrumentation.opentelemetry.io/otel-go-auto-target-exe: '/path/to/app'")
    ("  instrumentation.opentelemetry.io/inject-python: 'true'")
    ()
    ("Ограничения:")
    ("  - Go: только один контейнер, privileged: true")
    ("  - Init containers: не поддерживается для Go/Apache/NGINX")


if __name__ == "__main__":
    check()
