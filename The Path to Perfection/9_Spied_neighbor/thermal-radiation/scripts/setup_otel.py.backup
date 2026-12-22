#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""

from __future__ import annotations

import os


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    print("=" * 60)
    print("OpenTelemetry: интеграция в thermal_radiation.api")
    print("=" * 60)
    print()
    print("Добавьте в thermal_radiation/api.py:")
    print()
    print("  from thermal_radiation import tracing")
    print("  tracing.setup_tracing(")
    print("      service_name='thermal-radiation-api',")
    print("      endpoint=os.environ.get('OTEL_ENDPOINT', 'http://otel-collector:4317'),")
    print("  )")
    print("  tracing.instrument_fastapi(app)")
    print()
    print("Запустите otel-collector:")
    print("  cd observability/jaeger && docker compose up -d")
    print()
    print("Проверьте Jaeger UI: http://localhost:16686")
    print()
    print("=" * 60)


if __name__ == "__main__":
    setup_in_app()
