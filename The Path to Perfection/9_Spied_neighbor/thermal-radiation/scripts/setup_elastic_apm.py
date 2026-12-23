"""Настройка Elastic APM: инструкция."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/elastic-apm/apm-server.yml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Elastic APM на месте")
    ()
    ("Установка:")
    ("  pip install elastic-apm")
    ()
    ("Интеграция:")
    ("  from elasticapm.contrib.starlette import make_apm_client, ElasticAPM")
    ("  apm = make_apm_client({")
    ("      'SERVICE_NAME': 'thermal-radiation',")
    ("      'SERVER_URL': 'http://localhost:8200',")
    ("  })")
    ("  app.add_middleware(ElasticAPM, client=apm)")


def main():
    check()


if __name__ == "__main__":
    main()
