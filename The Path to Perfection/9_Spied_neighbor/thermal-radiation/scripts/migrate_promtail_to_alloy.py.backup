"""Миграция Promtail → Grafana Alloy"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def convert():
    promtail = ROOT / "observability/loki/promtail.yml"
    output = ROOT / "observability/alloy/config.alloy"
    if not promtail.exists():
        print(f"Нет {promtail}")
        sys.exit(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["alloy", "convert",
             "--source-format=promtail",
             f"--output={output}",
             str(promtail)],
            check=True, cwd=ROOT,
        )
        print(f"✓ Конвертировано: {output}")
    except FileNotFoundError:
        print("alloy не установлен. Скачайте: https://grafana.com/docs/alloy/")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"✗ Ошибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    convert()
