#!/usr/bin/env python
"""Генерация Colab-ссылок и бейджей для ноутбуков."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COLAB_BASE = "https://colab.research.google.com/github/{org}/{repo}/blob/main/"

BADGE_BASE = "https://colab.research.google.com/assets/colab-badge.svg"


def colab_url(notebook, org="your-org", repo="thermal-radiation"):
    """Ссылка на ноутбук в Colab."""
    return f"{COLAB_BASE.format(org=org, repo=repo)}{notebook}"


def colab_badge(notebook, org="your-org", repo="thermal-radiation"):
    """Markdown-бейдж для Colab."""
    url = colab_url(notebook, org, repo)
    return f"[![Open In Colab]({BADGE_BASE})]({url})"


def generate_readme_block():
    """Генерирует блок README с бейджами для всех ноутбуков."""
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    lines = ["## Открыть в Colab", ""]
    for nb in notebooks:
        rel = nb.relative_to(ROOT).as_posix()
        lines.append(f"- {colab_badge(rel)} `{rel}`")
    return "\n".join(lines)


def write_colab_readme():
    out = ROOT / "colab" / "README.md"
    content = (
        "# Google Colab\n\n"
        + generate_readme_block()
        + "\n\n## Установка в Colab\n\n"
        "```python\n"
        "!pip install thermal-radiation\n"
        "```\n\n"
        "## Ограничения\n\n"
        "- Сессия ~12 часов (лимит Colab).\n"
        "- GPU/TPU доступны бесплатно (ограниченно).\n"
        "- Не для продакшна.\n"
    )
    out.write_text(content)
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    write_colab_readme()
