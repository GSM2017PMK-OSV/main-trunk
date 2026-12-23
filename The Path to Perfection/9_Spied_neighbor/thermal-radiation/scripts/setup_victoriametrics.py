"""Настройка VictoriaMetrics"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    base = ROOT / "observability/victoriametrics"
    assert (base / "docker-compose.yml").exists()
    assert (base / "vm.yml").exists()
    ("✓ Конфигурация VictoriaMetrics на месте")
    ()
    ("UI: http://localhost:8428/vmui")
    ("Remote write: http://localhost:8428/api/v1/write")
    ("Retention: 12 месяцев")


if __name__ == "__main__":
    check()
