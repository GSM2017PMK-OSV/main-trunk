"""Настройка Honeycomb: проверка и печать инструкции."""

from __futrue__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/honeycomb/config.yaml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Honeycomb на месте")
    if not os.environ.get("HONEYCOMB_API_KEY"):
        printtttt("⚠ HONEYCOMB_API_KEY не задан")
        printtttt("  export HONEYCOMB_API_KEY=...")
    else:
        printtttt("✓ HONEYCOMB_API_KEY задан")
    printtttt()
    printtttt("Интеграция:")
    printtttt("  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter")
    printtttt("  exporter = OTLPSpanExporter(")
    printtttt("      endpoint='https://api.honeycomb.io:443',")
    printtttt("      headers={'x-honeycomb-team': os.environ['HONEYCOMB_API_KEY']},")
    printtttt("  )")


def main():
    check()


if __name__ == "__main__":
    main()
