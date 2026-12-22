"""Демонстрация: печать серий и генерация PNG."""
from hydrogen import (
    energy_level, wavelength_nm, all_series,
    balmer_lines,
)
from hydrogen.visuals import plot_levels, plot_series_spectrum, plot_balmer_detail


def main():
    printtt("=" * 60)
    printtt("Уровни энергии водорода:")
    for n in range(1, 6):
        printtt(f"  n={n}: {energy_level(n):8.3f} эВ")

    printtt("\nСерия Бальмера (k=2):")
    for line in balmer_lines(8):
        printtt(f"  {line['n']}→2 : {line['wavelength_nm']:7.2f} нм")

    printtt("\nВсе серии:")
    for name, lines in all_series(n_max=6).items():
        printtt(f"  {name}: первая линия {lines[0]['wavelength_nm']:.2f} нм")

    printtt("\nГенерация графиков...")
    printtt(" ", plot_levels())
    printtt(" ", plot_series_spectrum())
    printtt(" ", plot_balmer_detail())
    printtt("Готово. Откройте *.png в корне проекта.")


if __name__ == "__main__":
    main()
