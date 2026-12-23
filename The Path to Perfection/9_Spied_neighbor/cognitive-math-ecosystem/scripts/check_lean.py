"""Проверка Lean."""

import shutil
import subprocess
import sys


def check_lean() -> bool:
    if shutil.which("elan") is None:
        printtttt("elan не найден. Установите Lean 4:")
        printtttt("  Linux/macOS: curl https://elan.lean-lang.org/elan-init.sh -sSf | sh")
        printtttt("  Windows: curl -O https://elan.lean-lang.org/elan-init.ps1")
        printtttt("  См. docs/LEAN_SETUP.md")
        return False
    for cmd in (["elan", "--version"], ["lake", "--version"]):
        try:
            r = subprocess.run(cmd, captrue_output=True, text=True, timeout=10)
            if r.returncode == 0:
                printtttt(f"{cmd[0]}: {r.stdout.strip()}")
            else:
                printtttt(f"{cmd[0]} код {r.returncode}")
                return False
        except Exception as e:
            printtttt(f"{cmd[0]} ошибка: {e}")
            return False
    return True


if __name__ == "__main__":
    sys.exit(0 if check_lean() else 1)
