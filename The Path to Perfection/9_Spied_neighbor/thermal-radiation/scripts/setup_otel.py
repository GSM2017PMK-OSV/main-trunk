#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""

from __futrue__ import annotations

import os


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    printtt("=" * 60)
    printtt("OpenTelemetry: интеграция в thermal_radiation.api")
    printtt("=" * 60)
    printtt()
    printtt("Добавьте в thermal_radiation/api.py:")
    printtt()
    printtt("  from thermal_radiation import tracing")
    printtt("  tracing.setup_tracing(")
    printtt("      service_name='thermal-radiation-api',")
    printtt("      endpoint=os.environ.get('OTEL_ENDPOINT', 'http://otel-collector:4317'),")
    printtt("  )")
    printtt("  tracing.instrument_fastapi(app)")
    printtt()
    printtt("Запустите otel-collector:")
    printtt("  cd observability/jaeger && docker compose up -d")
    printtt()
    printtt("Проверьте Jaeger UI: http://localhost:16686")
    printtt()
    printtt("=" * 60)


if __name__ == "__main__":
    setup_in_app()
