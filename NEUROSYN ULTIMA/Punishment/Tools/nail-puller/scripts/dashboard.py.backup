#!/usr/bin/env python3
"""Dashboard — генерирует интерактивный HTML-дашборд по всем артефактам."""

import argparse
import json
from datetime import datetime
from pathlib import Path


def load_json(path: str) -> list | dict:
    p = Path(path)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def render_dashboard(jewelry, toy, repaired, nails) -> str:
    total_energy = sum(j.get("energy_yield", 0) for j in jewelry) if isinstance(jewelry, list) else 0
    total_size = sum(j.get("size", 0) for j in jewelry) if isinstance(jewelry, list) else 0
    repaired_count = len(repaired) if isinstance(repaired, list) else 0
    nails_count = len(nails) if isinstance(nails, list) else 0

    categories = {}
    if isinstance(jewelry, list):
        for j in jewelry:
            cat = j.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

    cat_rows = "".join(
        f"<tr><td>{c}</td><td>{n}</td></tr>" for c, n in sorted(categories.items())
    )

    toy_rows = ""
    if isinstance(toy, dict) and "toys" in toy:
        for t in toy["toys"]:
            toy_rows += (
                f"<tr><td>{t.get('id','')}</td>"
                f"<td>{t.get('weight','')}</td>"
                f"<td style='background:{t.get('color','#ccc')}'>{t.get('color','')}</td>"
                f"<td>{t.get('hint','')}</td></tr>"
            )

    repaired_rows = ""
    if isinstance(repaired, list):
        for r in repaired:
            repaired_rows += (
                f"<tr><td>{r.get('original_file','')}</td>"
                f"<td>{r.get('status','')}</td>"
                f"<td>{r.get('message','')}</td></tr>"
            )

    nails_rows = ""
    if isinstance(nails, list):
        for n in nails[:50]:
            nails_rows += (
                f"<tr><td>{n.get('file','')}</td>"
                f"<td>{n.get('category','')}</td>"
                f"<td>{n.get('description','')}</td></tr>"
            )

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>🔨 Nail Puller Dashboard</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; padding: 20px; background: #0f1117; color: #e6e6e6; }}
  h1, h2 {{ color: #ff6b6b; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 20px 0; }}
  .card {{ background: #1a1d27; border-radius: 12px; padding: 16px; border: 1px solid #2a2f3d; }}
  .card .value {{ font-size: 32px; font-weight: bold; color: #48dbfb; }}
  .card .label {{ font-size: 12px; color: #8a8f9c; text-transform: uppercase; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; background: #1a1d27; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #2a2f3d; font-size: 13px; }}
  th {{ background: #232733; color: #ff6b6b; }}
  .timestamp {{ color: #8a8f9c; font-size: 12px; }}
</style>
</head>
<body>
<h1>🔨 Nail Puller Dashboard</h1>
<p class="timestamp">Сгенерировано: {datetime.utcnow().isoformat()} UTC</p>

<div class="grid">
  <div class="card"><div class="value">{len(jewelry) if isinstance(jewelry, list) else 0}</div><div class="label">Переплавлено гвоздей</div></div>
  <div class="card"><div class="value">{total_energy}</div><div class="label">Энергия (единиц)</div></div>
  <div class="card"><div class="value">{total_size}</div><div class="label">Размер (байт)</div></div>
  <div class="card"><div class="value">{repaired_count}</div><div class="label">Починено</div></div>
  <div class="card"><div class="value">{nails_count}</div><div class="label">Найдено гвоздей</div></div>
</div>

<h2>📊 Категории гвоздей</h2>
<table>
  <tr><th>Категория</th><th>Количество</th></tr>
  {cat_rows or '<tr><td colspan="2">Нет данных</td></tr>'}
</table>

<h2>🧸 Игрушки для нейросети</h2>
<table>
  <tr><th>ID</th><th>Вес</th><th>Цвет</th><th>Урок</th></tr>
  {toy_rows or '<tr><td colspan="4">Нет игрушек</td></tr>'}
</table>

<h2>🩹 Patch Pilot: починка</h2>
<table>
  <tr><th>Файл</th><th>Статус</th><th>Сообщение</th></tr>
  {repaired_rows or '<tr><td colspan="3">Нет данных</td></tr>'}
</table>

<h2>🔍 Найденные гвозди (топ-50)</h2>
<table>
  <tr><th>Файл</th><th>Категория</th><th>Описание</th></tr>
  {nails_rows or '<tr><td colspan="3">Нет данных</td></tr>'}
</table>

<p class="timestamp">Nail Puller · AI Mother · Patch Pilot · единая математическая модель</p>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jewelry", default="jewelry.json")
    parser.add_argument("--toy", default="toy.json")
    parser.add_argument("--repaired", default="repaired.json")
    parser.add_argument("--nails", default="nails.json")
    parser.add_argument("--output", default="dashboard.html")
    args = parser.parse_args()

    jewelry = load_json(args.jewelry)
    toy = load_json(args.toy)
    repaired = load_json(args.repaired)
    nails = load_json(args.nails)

    html = render_dashboard(jewelry, toy, repaired, nails)
    Path(args.output).write_text(html, encoding="utf-8")
    print(f"📊 Дашборд сгенерирован: {args.output}")


if __name__ == "__main__":
    main()
