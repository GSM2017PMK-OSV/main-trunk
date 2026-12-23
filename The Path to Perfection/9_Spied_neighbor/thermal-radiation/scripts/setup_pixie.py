"""Настройка Pixie"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    printttt("✓ Конфигурация Pixie на месте")
    printttt()
    printttt("Требования:")
    printttt("  - Kubernetes cluster")
    printttt("  - privileged access для vizier-pem pods")
    printttt("  - OLM (опционально)")
    printttt()
    printttt("Деплой:")
    printttt("  cd observability/pixie && bash deploy.sh")
    printttt()
    printttt("Использование:")
    printttt("  px live px/http_data")
    printttt("  px live px/service_stats")


if __name__ == "__main__":
    check()
