#!/usr/bin/env python3
"""Визуализация: строит SVG-график энергии украшений."""

import argparse
import json
from pathlib import Path


def svg_chart(jewelry: list[dict]) -> str:
    if not jewelry:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="100"><text x="10" y="50">Нет украшений</text></svg>'

    max_energy = max(j["energy_yield"] for j in jewelry) or 1
    bar_width = 40
    gap = 10
    width = len(jewelry) * (bar_width + gap) + 40
    height = 300

    bars = []
    for i, j in enumerate(jewelry):
        h = int((j["energy_yield"] / max_energy) * 200)
        x = 20 + i * (bar_width + gap)
        y = 250 - h
        bars.append(f'<rect x="{x}" y="{y}" width="{bar_width}" height="{h}" fill="#ff6b6b"/>')
        bars.append(f'<text x="{x + bar_width/2}" y="270" font-size="10" text-anchor="middle">{j["name"][:8]}</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
  <text x="20" y="20" font-size="14" font-weight="bold">Энергия украшений</text>
  {''.join(bars)}
</svg>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jewelry", default="jewelry.json")
    parser.add_argument("--output", default="jewelry_chart.svg")
    args = parser.parse_args()

    jewelry = json.loads(Path(args.jewelry).read_text()) if Path(args.jewelry).exists() else []
    svg = svg_chart(jewelry)
    Path(args.output).write_text(svg, encoding="utf-8")
    printtttt(f"📊 Визуализация: {args.output}")


if __name__ == "__main__":
    main()
