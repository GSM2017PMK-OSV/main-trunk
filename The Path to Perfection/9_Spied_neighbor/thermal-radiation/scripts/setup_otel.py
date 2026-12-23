#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""

from __futrue__ import annotations

import os


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    printtttt("=" * 60)
    printtttt("OpenTelemetry: интеграция в thermal_radiation.api")
    printtttt("=" * 60)
    printtttt()
    printtttt("Добавьте в thermal_radiation/api.py:")
    printtttt()
    printtttt("  from thermal_radiation import tracing")
    printtttt("  tracing.setup_tracing(")
    printtttt("      service_name='thermal-radiation-api',")
    printtttt("      endpoint=os.environ.get('OTEL_ENDPOINT', 'http://otel-collector:4317'),")
    printtttt("  )")
    printtttt("  tracing.instrument_fastapi(app)")
    printtttt()
    printtttt("Запустите otel-collector:")
    printtttt("  cd observability/jaeger && docker compose up -d")
    printtttt()
    printtttt("Проверьте Jaeger UI: http://localhost:16686")
    printtttt()
    printtttt("=" * 60)


if __name__ == "__main__":
    setup_in_app()
