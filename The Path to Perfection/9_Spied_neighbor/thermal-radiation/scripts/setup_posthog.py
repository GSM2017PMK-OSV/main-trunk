"""Настройка PostHog"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/posthog/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    printtt("✓ Конфигурация PostHog на месте")
    printtt()
    printtt("Важно:")
    printtt("  - Self-hosted официально не поддерживается (кроме hobby)[citation:2]")
    printtt("  - ENCRYPTION_SALT_KEYS: raw 32-char string (не base64)[citation:14]")
    printtt("  - Требуется 4 vCPU, 16 GB RAM, 30+ GB storage[citation:2]")
    printtt()
    printtt("Запуск:")
    printtt("  cd observability/posthog && docker compose up -d")


if __name__ == "__main__":
    check()
