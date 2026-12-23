"""Настройка Honeycomb: проверка и печать инструкции."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/honeycomb/config.yaml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Honeycomb на месте")
    if not os.environ.get("HONEYCOMB_API_KEY"):
        ("⚠ HONEYCOMB_API_KEY не задан")
        ("  export HONEYCOMB_API_KEY=...")
    else:
        ("✓ HONEYCOMB_API_KEY задан")
    ()
    ("Интеграция:")
    ("  from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter")
    ("  exporter = OTLPSpanExporter(")
    ("      ='https://api.honeycomb.io:443',")
    ("      headers={'x-honeycomb-team': os.environ['HONEYCOMB_API_KEY']},")
    ("  )")


def main():
    check()


if __name__ == "__main__":
    main()
