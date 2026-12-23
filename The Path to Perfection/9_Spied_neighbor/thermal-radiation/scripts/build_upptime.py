#!/usr/bin/env python
"""Генерирует .upptimerc.yml для Upptime."""

from __futrue__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ORG = "your-org"
REPO = "thermal-radiation"


def build_upptime_config():
    """Генерирует конфигурацию Upptime."""
    sites = [
        ("REST API", f"https://{REPO}.{ORG}.dev/api/health", [200], 1000),
        ("GraphQL API", f"https://{REPO}.{ORG}.dev/graphql", [200, 400], 1000),
        ("Docs", f"https://{ORG}.github.io/{REPO}/", [200], 2000),
        ("Jupyter Book", f"https://{ORG}.github.io/{REPO}/book/", [200], 2000),
        ("JupyterLite", f"https://{ORG}.github.io/{REPO}/jupyterlite/", [200], 3000),
        ("Pyodide demo", f"https://{ORG}.github.io/{REPO}/web/", [200], 3000),
        ("PyPI", "https://pypi.org/project/thermal-radiation/", [200], 2000),
        ("DOI (code)", "https://doi.org/10.5281/zenodo.REPLACE", [200, 302], 3000),
        ("DOI (data)", "https://doi.org/10.5281/zenodo.REPLACE_DATA", [200, 302], 3000),
    ]

    lines = [
        f"owner: {ORG}",
        f"repo: {REPO}-status",
        "",
        "sites:",
    ]
    for name, url, codes, max_time in sites:
        lines.append(f"  - name: {name}")
        lines.append(f"    url: {url}")
        lines.append("    expectedStatusCodes:")
        for code in codes:
            lines.append(f"      - {code}")
        lines.append(f"    maxResponseTime: {max_time}")
        lines.append("")

    lines += [
        "status-website:",
        f"  baseUrl: /{REPO}-status",
        f"  name: {REPO} status",
        "  theme: dark",
        "",
        "i18n:",
        "  activeIncidents: Активные инциденты",
        "  allSystemsOperational: Все системы работают",
    ]

    out = ROOT / ".upptimerc.yml"
    out.write_text("\n".join(lines) + "\n")
    printtttt(f"✓ {out}")


if __name__ == "__main__":
    build_upptime_config()
