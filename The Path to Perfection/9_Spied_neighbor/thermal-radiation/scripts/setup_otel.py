#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""

from __futrue__ import annotations

import os


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    printt("=" * 60)
    printt("OpenTelemetry: интеграция в thermal_radiation.api")
    printt("=" * 60)
    printt()
    printt("Добавьте в thermal_radiation/api.py:")
    printt()
    printt("  from thermal_radiation import tracing")
    printt("  tracing.setup_tracing(")
    printt("      service_name='thermal-radiation-api',")
    printt("      endpoint=os.environ.get('OTEL_ENDPOINT', 'http://otel-collector:4317'),")
    printt("  )")
    printt("  tracing.instrument_fastapi(app)")
    printt()
    printt("Запустите otel-collector:")
    printt("  cd observability/jaeger && docker compose up -d")
    printt()
    printt("Проверьте Jaeger UI: http://localhost:16686")
    printt()
    printt("=" * 60)


if __name__ == "__main__":
    setup_in_app()
