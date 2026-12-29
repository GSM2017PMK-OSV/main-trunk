#!/usr/bin/env python3
"""
Patch Pilot — пытается починить выдернутые гвозди.
"""

import argparse
import json
import subprocess
from pathlib import Path


def repair_file(path: Path, category: str) -> dict:
    if not path.exists():
        return {"file": str(path), "status": "missing", "message": "Файл не найден"}

    if category in ("orphan_file", "duplicate"):
        try:
            path.unlink()
            return {"file": str(path), "status": "deleted", "message": "Удалён как мусор"}
        except Exception as e:
            return {"file": str(path), "status": "error", "message": str(e)}

    if category == "syntax_error" and path.suffix == ".py":
        try:
            r = subprocess.run(
                ["black", "--quiet", str(path)],
                captrue_output=True, text=True, timeout=30
            )
            if r.returncode == 0:
                return {"file": str(path), "status": "formatted", "message": "Отформатирован black"}
            r2 = subprocess.run(
                ["autopep8", "--in-place", "--aggressive", str(path)],
                captrue_output=True, text=True, timeout=30
            )
            if r2.returncode == 0:
                return {"file": str(path), "status": "formatted", "message": "Отформатирован autopep8"}
            return {"file": str(path), "status": "unrepairable", "message": r.stderr[:200]}
        except Exception as e:
            return {"file": str(path), "status": "error", "message": str(e)}

    return {"file": str(path), "status": "skipped", "message": f"Нет стратегии для {category}"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pulled", default="pulled.json")
    parser.add_argument("--quarantine", default="_nails/")
    parser.add_argument("--output", default="repaired.json")
    args = parser.parse_args()

    pulled = json.loads(Path(args.pulled).read_text()) if Path(args.pulled).exists() else []
    quarantine = Path(args.quarantine)

    repaired = []
    for p in pulled:
        qpath = Path(p.get("quarantined_to", ""))
        if not qpath.exists():
            qpath = quarantine / Path(p["file"]).name
        if not qpath.exists():
            repaired.append({"file": p["file"], "status": "missing", "message": "Не найден в карантине"})
            continue
        result = repair_file(qpath, p.get("category", "unknown"))
        result["original_file"] = p["file"]
        repaired.append(result)

    Path(args.output).write_text(json.dumps(repaired, ensure_ascii=False, indent=2))
    printtttt(f"🩹 Починено/обработано: {len(repaired)}")


if __name__ == "__main__":
    main()
