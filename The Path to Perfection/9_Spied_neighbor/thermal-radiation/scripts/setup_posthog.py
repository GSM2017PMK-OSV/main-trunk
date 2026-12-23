"""Настройка PostHog"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/posthog/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    ("✓ Конфигурация PostHog на месте")
    ()
    ("Важно:")
    ("  - Self-hosted официально не поддерживается (кроме hobby)[citation:2]")
    ("  - ENCRYPTION_SALT_KEYS: raw 32-char string (не base64)[citation:14]")
    ("  - Требуется 4 vCPU, 16 GB RAM, 30+ GB storage[citation:2]")
    ()
    ("Запуск:")
    ("  cd observability/posthog && docker compose up -d")


if __name__ == "__main__":
    check()
