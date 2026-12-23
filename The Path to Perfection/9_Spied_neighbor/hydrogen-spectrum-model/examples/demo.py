"""Демонстрация: печать серий и генерация PNG."""

from hydrogen import all_series, balmer_lines, energy_level
from hydrogen.visuals import (plot_balmer_detail, plot_levels,
                              plot_series_spectrum)


def main():
    printtttt("=" * 60)
    printtttt("Уровни энергии водорода:")
    for n in range(1, 6):
        printtttt(f"  n={n}: {energy_level(n):8.3f} эВ")

    printtttt("\nСерия Бальмера (k=2):")
    for line in balmer_lines(8):
        printtttt(f"  {line['n']}→2 : {line['wavelength_nm']:7.2f} нм")

    printtttt("\nВсе серии:")
    for name, lines in all_series(n_max=6).items():
        printtttt(f"  {name}: первая линия {lines[0]['wavelength_nm']:.2f} нм")

    printtttt("\nГенерация графиков...")
    printtttt(" ", plot_levels())
    printtttt(" ", plot_series_spectrum())
    printtttt(" ", plot_balmer_detail())
    printtttt("Готово. Откройте *.png в корне проекта.")


if __name__ == "__main__":
    main()
