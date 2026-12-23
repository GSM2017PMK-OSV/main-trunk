"""Настройка Pixie"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    deploy = ROOT / "observability/pixie/deploy.sh"
    assert deploy.exists(), f"Нет {deploy}"
    ("✓ Конфигурация Pixie на месте")
    ()
    ("Требования:")
    ("  - Kubernetes cluster")
    ("  - privileged access для vizier-pem pods")
    ("  - OLM (опционально)")
    ()
    ("Деплой:")
    ("  cd observability/pixie && bash deploy.sh")
    ()
    ("Использование:")
    ("  px live px/http_data")
    ("  px live px/service_stats")


if __name__ == "__main__":
    check()
