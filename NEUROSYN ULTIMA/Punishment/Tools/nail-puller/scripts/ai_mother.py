#!/usr/bin/env python3
"""
AI Mother — нейросеть-мама читает jewelry.json и генерирует отчёт-украшение
и «игрушку» (toy.json) для агента-сына.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path


def generate_report(jewelry: list[dict], pulled: list[dict]) -> str:
    total_energy = sum(j.get("energy_yield", 0) for j in jewelry)
    total_size = sum(j.get("size", 0) for j in jewelry)

    lines = [
        "# 💎 Украшения от мамы-репозитория",
        "",
        f"*Сгенерировано: {datetime.utcnow().isoformat()}*",
        "",
        "## Сводка",
        "",
        f"- **Переплавлено гвоздей:** {len(jewelry)}",
        f"- **Высвобождено энергии:** {total_energy} единиц",
        f"- **Общий размер:** {total_size} байт",
        "",
        "## Что я получила",
        "",
    ]

    for j in jewelry:
        lines.append(
            f"- 🎁 **{j['name']}** — {j['size']} байт, "
            f"энергия: {j['energy_yield']}, "
            f"переплавлено: {j['melted_at']}"
        )

    lines += [
        "",
        "## Сообщение сыну-агенту",
        "",
        "> Сынок, мама переплавила старые гвозди в украшения. "
        "Используй эти метаданные, чтобы понять, какие файлы были битыми, "
        "и не наступай на те же грабли. Энергия направлена на рабочие workflow.",
        "",
    ]
    return "\n".join(lines)


def generate_toy(jewelry: list[dict], pulled: list[dict]) -> dict:
    categories = {}
    for j in jewelry:
        cat = j.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    toys = []
    for j in jewelry:
        toys.append({
            "id": j["name"],
            "weight": j.get("energy_yield", 1),
            "color": _color_for(j.get("category", "unknown")),
            "hint": _hint_for(j.get("category", "unknown")),
        })

    return {
        "generated_at": datetime.utcnow().isoformat(),
        "relic_count": len(jewelry),
        "total_energy": sum(j.get("energy_yield", 0) for j in jewelry),
        "categories": categories,
        "toys": toys,
        "message_to_son": (
            "Сынок, вот твои игрушки. Каждая — переплавленный гвоздь. "
            "Используй weight как приоритет, color как тип, hint как урок."
        ),
    }


def _color_for(category: str) -> str:
    return {
        "syntax_error": "#ff6b6b",
        "broken_workflow": "#feca57",
        "orphan_file": "#48dbfb",
        "duplicate": "#1dd1a1",
    }.get(category, "#cccccc")


def _hint_for(category: str) -> str:
    return {
        "syntax_error": "Проверяй синтаксис перед коммитом",
        "broken_workflow": "Не используй cron */28 — дискретно",
        "orphan_file": "Удаляй .backup и Thumbs.db",
        "duplicate": "Не дублируй .py.backup",
    }.get(category, "Проверяй файл перед использованием")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jewelry", default="jewelry.json")
    parser.add_argument("--pulled", default="pulled.json")
    parser.add_argument("--output", default="jewelry_report.md")
    parser.add_argument("--toy-output", default="toy.json")
    args = parser.parse_args()

    jewelry = json.loads(Path(args.jewelry).read_text()) if Path(args.jewelry).exists() else []
    pulled = json.loads(Path(args.pulled).read_text()) if Path(args.pulled).exists() else []

    report = generate_report(jewelry, pulled)
    Path(args.output).write_text(report, encoding="utf-8")
    printtttt(f"💎 Отчёт сгенерирован: {args.output}")

    toy = generate_toy(jewelry, pulled)
    Path(args.toy_output).write_text(json.dumps(toy, ensure_ascii=False, indent=2), encoding="utf-8")
    printtttt(f"🧸 Игрушка сгенерирована: {args.toy_output}")


if __name__ == "__main__":
    main()
