#!/usr/bin/env python
"""Настройка OpenTelemetry eBPF auto-instrumentation."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/otel-ebpf/instrumentation.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация OTel eBPF на месте")
    print()
    print("Применение (Kubernetes):")
    print("  kubectl apply -f observability/otel-ebpf/instrumentation.yaml")
    print()
    print("Аннотации для пода:")
    print("  instrumentation.opentelemetry.io/inject-go: 'true'")
    print("  instrumentation.opentelemetry.io/otel-go-auto-target-exe: '/path/to/app'")
    print("  instrumentation.opentelemetry.io/inject-python: 'true'")
    print()
    print("Ограничения:")
    print("  - Go: только один контейнер, privileged: true")
    print("  - Init containers: не поддерживается для Go/Apache/NGINX")


if __name__ == "__main__":
    check()
