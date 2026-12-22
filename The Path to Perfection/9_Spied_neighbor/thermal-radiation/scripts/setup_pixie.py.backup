"""Настройка Pixie"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    print("✓ Конфигурация Pixie на месте")
    print()
    print("Требования:")
    print("  - Kubernetes cluster")
    print("  - privileged access для vizier-pem pods")
    print("  - OLM (опционально)")
    print()
    print("Деплой:")
    print("  cd observability/pixie && bash deploy.sh")
    print()
    print("Использование:")
    print("  px live px/http_data")
    print("  px live px/service_stats")


if __name__ == "__main__":
    check()
