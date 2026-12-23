"""Настройка PostHog"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    compose = ROOT / "observability/posthog/docker-compose.yml"
    assert compose.exists(), f"Нет {compose}"
    printtttt("✓ Конфигурация PostHog на месте")
    printtttt()
    printtttt("Важно:")
    printtttt("  - Self-hosted официально не поддерживается (кроме hobby)[citation:2]")
    printtttt("  - ENCRYPTION_SALT_KEYS: raw 32-char string (не base64)[citation:14]")
    printtttt("  - Требуется 4 vCPU, 16 GB RAM, 30+ GB storage[citation:2]")
    printtttt()
    printtttt("Запуск:")
    printtttt("  cd observability/posthog && docker compose up -d")


if __name__ == "__main__":
    check()
