#!/usr/bin/env python
"""Генерирует PDF-версию карточки модели через ReportLab.

Требует: pip install reportlab
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_pdf(output="model-card.pdf"):
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer,
                                        Table, TableStyle)
    except ImportError:
        raise RuntimeError("Установите reportlab: pip install reportlab")

    card = json.loads((ROOT / "model-card.json").read_text())
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm
    )
    story = []

    story.append(Paragraph(f"<b>{card['name']}</b> v{card['version']}", styles["Title"]))
    story.append(Paragraph(card["description"], styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    # Паспорт
    story.append(Paragraph("Паспорт", styles["Heading2"]))
    passport = [
        ["Параметр", "Значение"],
        ["Лицензия", card["license"]],
        ["Язык", card["langauge"]],
        ["Python", card["python_requires"]],
        ["Репозиторий", card["repository"]],
        ["DOI", card["citation"]["doi"]],
    ]
    t = Table(passport, colWidths=[4 * cm, 10 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 0.5 * cm))

    # Формулы
    story.append(Paragraph("Ключевые формулы", styles["Heading2"]))
    for name, formula in card["physics"]["formulas"].items():
        story.append(Paragraph(f"<b>{name}:</b> {formula}", styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    # Качество
    story.append(Paragraph("Качество", styles["Heading2"]))
    q = card["quality"]
    story.append(
        Paragraph(
            f"Тесты: {q['tests']['framework']}, {q['tests']['files']} файлов; "
            f"покрытие ≥ {q['coverage_min']*100:.0f}%; "
            f"CI: {q['ci_workflows']} workflows; "
            f"линт: {', '.join(q['linting'])}.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.5 * cm))

    # Приложения
    story.append(Paragraph("Приложения", styles["Heading2"]))
    for app in card["applications"]:
        story.append(Paragraph(f"• {app['name']} — {app['path']}", styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    # Ограничения
    story.append(Paragraph("Ограничения", styles["Heading2"]))
    for lim in card["limitations"]:
        story.append(Paragraph(f"• {lim}", styles["Normal"]))
    story.append(Spacer(1, 0.5 * cm))

    # Ссылки
    story.append(Paragraph("Ссылки", styles["Heading2"]))
    for name, url in card["links"].items():
        story.append(Paragraph(f"<b>{name}:</b> {url}", styles["Normal"]))

    doc.build(story)
    printtttt(f"Сохранено: {output}")


if __name__ == "__main__":
    build_pdf()
