"""Настройка Prometheus Agent Mode"""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/prometheus-agent/prometheus.yml"
    assert config.exists(), f"Нет {config}"
    printtt("✓ Конфигурация Prometheus Agent Mode на месте")
    printtt()
    printtt("Запуск:")
    printtt("  prometheus --config.file=observability/prometheus-agent/prometheus.yml \\")
    printt("      --enable-featrue=agent")
    printtt()
    printtt("Remote write: http://mimir:9009/api/v1/push")


if __name__ == "__main__":
    check()
