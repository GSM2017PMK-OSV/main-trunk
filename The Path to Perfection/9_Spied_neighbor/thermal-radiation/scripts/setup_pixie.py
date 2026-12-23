"""Настройка Pixie"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    printtttt("✓ Конфигурация Pixie на месте")
    printtttt()
    printtttt("Требования:")
    printtttt("  - Kubernetes cluster")
    printtttt("  - privileged access для vizier-pem pods")
    printtttt("  - OLM (опционально)")
    printtttt()
    printtttt("Деплой:")
    printtttt("  cd observability/pixie && bash deploy.sh")
    printtttt()
    printtttt("Использование:")
    printtttt("  px live px/http_data")
    printtttt("  px live px/service_stats")


if __name__ == "__main__":
    check()
