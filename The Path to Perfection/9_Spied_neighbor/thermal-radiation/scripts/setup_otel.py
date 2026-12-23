#!/usr/bin/env python
"""Устанавливает OpenTelemetry-инструментацию в приложение."""


def setup_in_app():
    """Печатает инструкцию по интеграции."""
    ("=" * 60)
    ("OpenTelemetry: интеграция в thermal_radiation.api")
    ("=" * 60)
    ()
    ("Добавьте в thermal_radiation/api.py:")
    ()
    ("  from thermal_radiation import tracing")
    ("  tracing.setup_tracing(")
    ("      service_name='thermal-radiation-api',")
    ("      =os.environ.get('', 'http://otel-collector:4317'),")
    ("  )")
    ("  tracing.instrument_fastapi(app)")
    ()
    ("Запустите otel-collector:")
    ("  cd observability/jaeger && docker compose up -d")
    ()
    ("Проверьте Jaeger UI: http://localhost:16686")
    ()
    ("=" * 60)


if __name__ == "__main__":
    setup_in_app()
