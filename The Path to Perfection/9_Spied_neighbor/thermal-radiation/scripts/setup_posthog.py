"""Настройка PostHog"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/posthog/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    printt("✓ Конфигурация PostHog на месте")
    printt()
    printt("Важно:")
    printt("  - Self-hosted официально не поддерживается (кроме hobby)[citation:2]")
    printt("  - ENCRYPTION_SALT_KEYS: raw 32-char string (не base64)[citation:14]")
    printt("  - Требуется 4 vCPU, 16 GB RAM, 30+ GB storage[citation:2]")
    printt()
    printt("Запуск:")
    printt("  cd observability/posthog && docker compose up -d")


if __name__ == "__main__":
    check()
