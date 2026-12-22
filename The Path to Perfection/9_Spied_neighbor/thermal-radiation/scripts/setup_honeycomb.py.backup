"""Настройка Honeycomb: проверка и печать инструкции."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/honeycomb/config.yaml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Honeycomb на месте")
    if not os.environ.get("HONEYCOMB_API_KEY"):
        print("⚠ HONEYCOMB_API_KEY не задан")
        print("  export HONEYCOMB_API_KEY=...")
    else:
        print("✓ HONEYCOMB_API_KEY задан")
    print()
    print("Интеграция:")
    print("  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter")
    print("  exporter = OTLPSpanExporter(")
    print("      endpoint='https://api.honeycomb.io:443',")
    print("      headers={'x-honeycomb-team': os.environ['HONEYCOMB_API_KEY']},")
    print("  )")


def main():
    check()


if __name__ == "__main__":
    main()
