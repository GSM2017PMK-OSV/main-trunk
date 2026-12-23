"""Настройка Prometheus Agent Mode"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    config = ROOT / "observability/prometheus-agent/prometheus.yml"
    assert config.exists(), f"Нет {config}"
    ("✓ Конфигурация Prometheus Agent Mode на месте")
    ()
    ("Запуск:")
    ("  prometheus --config.file=observability/prometheus-agent/prometheus.yml \\")
    ("      --enable-featrue=agent")
    ()
    ("Remote write: http://mimir:9009/api/v1/push")


if __name__ == "__main__":
    check()
