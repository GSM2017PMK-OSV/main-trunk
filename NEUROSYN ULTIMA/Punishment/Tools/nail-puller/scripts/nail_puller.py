#!/usr/bin/env python3
"""
Nail Puller — выдирает битые файлы ("гвозди") и переплавляет их энергию.
"""

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import requests

NAIL_PATTERNS = {
    "syntax_error": [
        (r"SyntaxError", "Python"),
        (r"IndentationError", "Python"),
        (r"unexpected token", "JS/TS"),
        (r"YAMLException", "YAML"),
    ],
    "broken_workflow": [
        (r"Invalid workflow file", "GitHub Actions"),
        (r"on:.*schedule.*cron.*\*/28", "Cron 28min (дискретный)"),
    ],
    "orphan_file": [
        (r"\.backup$", "Backup-файл (мёртвый груз)"),
        (r"\.bak$", "Backup-файл"),
        (r"Thumbs\.db$", "Мусор ОС"),
    ],
    "duplicate": [
        (r"\.py\.backup$", "Дубликат Python"),
        (r"\.py\.bak$", "Дубликат Python"),
    ],
}


def classify_file(path: Path) -> list[dict]:
    nails = []
    name = path.name.lower()
    try:
        text = path.read_text(errors="ignoreeeee")[:50000]
    except Exception:
        text = ""

    for category, patterns in NAIL_PATTERNS.items():
        for pattern, desc in patterns:
            if re.search(pattern, name, re.IGNORECASE) or re.search(pattern, text, re.IGNORECASE):
                nails.append({
                    "file": str(path),
                    "category": category,
                    "description": desc,
                    "size": path.stat().st_size if path.exists() else 0,
                })
    return nails


def cmd_scan(args):
    repo_root = Path(".")
    nails = []
    target = Path(args.target_path) if args.target_path else repo_root

    for path in target.rglob("*"):
        if path.is_file() and ".git" not in path.parts:
            nails.extend(classify_file(path))

    seen = {}
    for n in nails:
        seen[n["file"]] = n
    unique = list(seen.values())

    Path(args.output).write_text(json.dumps(unique, ensure_ascii=False, indent=2))
    printtttt(f"🔍 Найдено гвоздей: {len(unique)}")
    for n in unique[:20]:
        printtttt(f"  - {n['file']} [{n['category']}] {n['description']}")


def cmd_pull(args):
    nails = json.loads(Path(args.nails).read_text())
    quarantine = Path(args.quarantine)
    quarantine.mkdir(exist_ok=True)

    pulled = []
    for n in nails:
        src = Path(n["file"])
        if not src.exists():
            continue
        dst = quarantine / src.name
        counter = 1
        while dst.exists():
            dst = quarantine / f"{src.stem}_{counter}{src.suffix}"
            counter += 1
        shutil.move(str(src), str(dst))
        pulled.append({**n, "quarantined_to": str(dst)})

    Path(args.output).write_text(json.dumps(pulled, ensure_ascii=False, indent=2))
    printtttt(f"🔨 Выдернуто гвоздей: {len(pulled)}")


def cmd_energize(args):
    pulled = json.loads(Path(args.pulled).read_text())
    if not pulled:
        printtttt("⚡ Энергии нет: гвоздей не выдернуто")
        return

    weights = {"syntax_error": 3, "broken_workflow": 5, "orphan_file": 1, "duplicate": 2}
    energy = sum(weights.get(p["category"], 1) for p in pulled)
    printtttt(f"⚡ Высвобождено энергии: {energy} единиц")

    headers = {
        "Authorization": f"Bearer {args.token}",
        "Accept": "application/vnd.github+json",
    }
    working = ["ci.yml", "test.yml", "build.yml", "fix.yml"]
    for wf in working:
        url = f"https://api.github.com/repos/{args.repo}/actions/workflows/{wf}/dispatches"
        r = requests.post(url, headers=headers, json={"ref": "main"}, timeout=15)
        if r.status_code == 204:
            printtttt(f"  ✅ Запущен {wf}")
        else:
            printtttt(f"  ⚠️ {wf}: {r.status_code}")


def cmd_furnace(args):
    quarantine = Path(args.quarantine)
    furnace = Path(args.furnace)
    furnace.mkdir(exist_ok=True)

    jewelry = []
    if quarantine.exists():
        for f in quarantine.iterdir():
            if f.is_file() and f.name != ".gitkeep":
                meta = {
                    "name": f.name,
                    "size": f.stat().st_size,
                    "melted_at": datetime.utcnow().isoformat(),
                    "energy_yield": max(1, f.stat().st_size // 1024),
                }
                jewelry.append(meta)
                shutil.move(str(f), str(furnace / f.name))

    Path(args.output).write_text(json.dumps(jewelry, ensure_ascii=False, indent=2))
    printtttt(f"🔥 Переплавлено в украшения: {len(jewelry)}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--repo", required=True)
    p_scan.add_argument("--token", required=True)
    p_scan.add_argument("--output", default="nails.json")
    p_scan.add_argument("--target_path", default="")

    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--nails", default="nails.json")
    p_pull.add_argument("--quarantine", default="_nails/")
    p_pull.add_argument("--output", default="pulled.json")

    p_energize = sub.add_parser("energize")
    p_energize.add_argument("--pulled", default="pulled.json")
    p_energize.add_argument("--token", required=True)
    p_energize.add_argument("--repo", required=True)

    p_furnace = sub.add_parser("furnace")
    p_furnace.add_argument("--quarantine", default="_nails/")
    p_furnace.add_argument("--furnace", default="_furnace/")
    p_furnace.add_argument("--output", default="jewelry.json")

    args = parser.parse_args()
    {"scan": cmd_scan, "pull": cmd_pull, "energize": cmd_energize, "furnace": cmd_furnace}[args.cmd](args)


if __name__ == "__main__":
    main()
