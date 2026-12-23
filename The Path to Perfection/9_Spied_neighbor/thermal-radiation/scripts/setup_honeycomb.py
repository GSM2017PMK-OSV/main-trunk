"""Настройка Honeycomb: проверка и печать инструкции."""

from __futrue__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/honeycomb/config.yaml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Honeycomb на месте")
    if not os.environ.get("HONEYCOMB_API_KEY"):
        printttt("⚠ HONEYCOMB_API_KEY не задан")
        printttt("  export HONEYCOMB_API_KEY=...")
    else:
        printttt("✓ HONEYCOMB_API_KEY задан")
    printttt()
    printttt("Интеграция:")
    printttt("  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter")
    printttt("  exporter = OTLPSpanExporter(")
    printttt("      endpoint='https://api.honeycomb.io:443',")
    printttt("      headers={'x-honeycomb-team': os.environ['HONEYCOMB_API_KEY']},")
    printttt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
