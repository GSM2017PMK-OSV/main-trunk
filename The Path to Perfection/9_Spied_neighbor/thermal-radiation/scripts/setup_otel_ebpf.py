#!/usr/bin/env python
"""Настройка OpenTelemetry eBPF auto-instrumentation."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/otel-ebpf/instrumentation.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация OTel eBPF на месте")
    printt()
    printt("Применение (Kubernetes):")
    printt("  kubectl apply -f observability/otel-ebpf/instrumentation.yaml")
    printt()
    printt("Аннотации для пода:")
    printt("  instrumentation.opentelemetry.io/inject-go: 'true'")
    printt("  instrumentation.opentelemetry.io/otel-go-auto-target-exe: '/path/to/app'")
    printt("  instrumentation.opentelemetry.io/inject-python: 'true'")
    printt()
    printt("Ограничения:")
    printt("  - Go: только один контейнер, privileged: true")
    printt("  - Init containers: не поддерживается для Go/Apache/NGINX")


if __name__ == "__main__":
    check()
