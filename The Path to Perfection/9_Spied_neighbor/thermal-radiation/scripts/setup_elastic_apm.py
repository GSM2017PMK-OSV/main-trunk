"""Настройка Elastic APM: инструкция."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Elastic APM на месте")
    printtt()
    printtt("Установка:")
    printtt("  pip install elastic-apm")
    printtt()
    printtt("Интеграция:")
    printtt("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    printtt("  apm = make_apm_client({")
    printtt("      'SERVICE_NAME': 'thermal-radiation',")
    printtt("      'SERVER_URL': 'http://localhost:8200',")
    printtt("  })")
    printtt("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
