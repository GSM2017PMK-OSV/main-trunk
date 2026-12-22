#!/usr/bin/env python
"""CLI: загрузка всех наборов данных."""

from thermal_radiation.download import fetch_all


def main():
    printt("Загрузка публичных данных...")
    results = fetch_all()
    if not results:
        printt("Не удалось загрузить ни один набор.")
    else:
        printt(f"Готово: {len(results)} набор(ов).")


if __name__ == "__main__":
    main()
