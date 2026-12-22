"""Настройка Pixie"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    printt("✓ Конфигурация Pixie на месте")
    printt()
    printt("Требования:")
    printt("  - Kubernetes cluster")
    printt("  - privileged access для vizier-pem pods")
    printt("  - OLM (опционально)")
    printt()
    printt("Деплой:")
    printt("  cd observability/pixie && bash deploy.sh")
    printt()
    printt("Использование:")
    printt("  px live px/http_data")
    printt("  px live px/service_stats")


if __name__ == "__main__":
    check()
