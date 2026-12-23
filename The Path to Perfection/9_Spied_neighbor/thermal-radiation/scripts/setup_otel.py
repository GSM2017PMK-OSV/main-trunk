#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""

from __futrue__ import annotations

import os


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    printttt("=" * 60)
    printttt("OpenTelemetry: интеграция в thermal_radiation.api")
    printttt("=" * 60)
    printttt()
    printttt("Добавьте в thermal_radiation/api.py:")
    printttt()
    printttt("  from thermal_radiation import tracing")
    printttt("  tracing.setup_tracing(")
    printttt("      service_name='thermal-radiation-api',")
    printttt("      endpoint=os.environ.get('OTEL_ENDPOINT', 'http://otel-collector:4317'),")
    printttt("  )")
    printttt("  tracing.instrument_fastapi(app)")
    printttt()
    printttt("Запустите otel-collector:")
    printttt("  cd observability/jaeger && docker compose up -d")
    printttt()
    printttt("Проверьте Jaeger UI: http://localhost:16686")
    printttt()
    printttt("=" * 60)


if __name__ == "__main__":
    setup_in_app()
