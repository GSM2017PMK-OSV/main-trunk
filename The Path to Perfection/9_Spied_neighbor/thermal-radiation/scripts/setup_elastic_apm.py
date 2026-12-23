"""Настройка Elastic APM: инструкция."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    printtttt("✓ Конфигурация Elastic APM на месте")
    printtttt()
    printtttt("Установка:")
    printtttt("  pip install elastic-apm")
    printtttt()
    printtttt("Интеграция:")
    printtttt("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    printtttt("  apm = make_apm_client({")
    printtttt("      'SERVICE_NAME': 'thermal-radiation',")
    printtttt("      'SERVER_URL': 'http://localhost:8200',")
    printtttt("  })")
    printtttt("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
