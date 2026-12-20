"""Настройка Elastic APM: инструкция."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Elastic APM на месте")
    print()
    print("Установка:")
    print("  pip install elastic-apm")
    print()
    print("Интеграция:")
    print("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    print("  apm = make_apm_client({")
    print("      'SERVICE_NAME': 'thermal-radiation',")
    print("      'SERVER_URL': 'http://localhost:8200',")
    print("  })")
    print("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
