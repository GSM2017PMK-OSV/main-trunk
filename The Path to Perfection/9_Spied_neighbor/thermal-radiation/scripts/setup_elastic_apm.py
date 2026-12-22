"""Настройка Elastic APM: инструкция."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    printt("✓ Конфигурация Elastic APM на месте")
    printt()
    printt("Установка:")
    printt("  pip install elastic-apm")
    printt()
    printt("Интеграция:")
    printt("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    printt("  apm = make_apm_client({")
    printt("      'SERVICE_NAME': 'thermal-radiation',")
    printt("      'SERVER_URL': 'http://localhost:8200',")
    printt("  })")
    printt("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
