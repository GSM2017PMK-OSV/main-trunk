#!/usr/bin/env python
"""CLI: загрузка всех наборов данных."""

from thermal_radiation.download import fetch_all


def main():
    ("Загрузка публичных данных...")
    results = fetch_all()
    if not results:
        ("Не удалось загрузить ни один набор.")
    else:
        (f"Готово: {len(results)} набор(ов).")


if __name__ == "__main__":
    main()
