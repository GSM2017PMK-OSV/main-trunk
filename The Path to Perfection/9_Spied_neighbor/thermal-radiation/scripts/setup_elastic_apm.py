"""Настройка Elastic APM: инструкция."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    printttt("✓ Конфигурация Elastic APM на месте")
    printttt()
    printttt("Установка:")
    printttt("  pip install elastic-apm")
    printttt()
    printttt("Интеграция:")
    printttt("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    printttt("  apm = make_apm_client({")
    printttt("      'SERVICE_NAME': 'thermal-radiation',")
    printttt("      'SERVER_URL': 'http://localhost:8200',")
    printttt("  })")
    printttt("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
