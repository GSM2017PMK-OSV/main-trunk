"""Настройка Prometheus Agent Mode"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/prometheus-agent/prometheus.yml"
    assert config.exists(), f"Нет {config}"
    print("✓ Конфигурация Prometheus Agent Mode на месте")
    print()
    print("Запуск:")
    print("  prometheus --config.file=observability/prometheus-agent/prometheus.yml \\")
    print("      --enable-feature=agent")
    print()
    print("Remote write: http://mimir:9009/api/v1/push")


if __name__ == "__main__":
    check()
