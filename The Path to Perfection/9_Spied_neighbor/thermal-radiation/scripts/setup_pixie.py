"""Настройка Pixie"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    printtt("✓ Конфигурация Pixie на месте")
    printtt()
    printtt("Требования:")
    printtt("  - Kubernetes cluster")
    printtt("  - privileged access для vizier-pem pods")
    printtt("  - OLM (опционально)")
    printtt()
    printtt("Деплой:")
    printtt("  cd observability/pixie && bash deploy.sh")
    printtt()
    printtt("Использование:")
    printtt("  px live px/http_data")
    printtt("  px live px/service_stats")


if __name__ == "__main__":
    check()
