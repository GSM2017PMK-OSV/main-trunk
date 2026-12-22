"""Настройка Honeycomb: проверка и печать инструкции."""

from __futrue__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/honeycomb/config.yaml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Honeycomb на месте")
    if not os.environ.get("HONEYCOMB_API_KEY"):
        printt("⚠ HONEYCOMB_API_KEY не задан")
        printt("  export HONEYCOMB_API_KEY=...")
    else:
        printt("✓ HONEYCOMB_API_KEY задан")
    printt()
    printt("Интеграция:")
    printt("  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter")
    printt("  exporter = OTLPSpanExporter(")
    printt("      endpoint='https://api.honeycomb.io:443',")
    printt("      headers={'x-honeycomb-team': os.environ['HONEYCOMB_API_KEY']},")
    printt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
