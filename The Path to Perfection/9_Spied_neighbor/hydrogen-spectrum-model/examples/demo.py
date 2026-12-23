"""Демонстрация: печать серий и генерация PNG."""

from hydrogen import all_series, balmer_lines, energy_level
from hydrogen.visuals import (plot_balmer_detail, plot_levels,
                              plot_series_spectrum)


def main():
    ("=" * 60)
    ("Уровни энергии водорода:")
    for n in range(1, 6):
        (f"  n={n}: {energy_level(n):8.3f} эВ")

    ("\nСерия Бальмера (k=2):")
    for line in balmer_lines(8):
        (f"  {line['n']}→2 : {line['wavelength_nm']:7.2f} нм")

    ("\nВсе серии:")
    for name, lines in all_series(n_max=6).items():
        (f"  {name}: первая линия {lines[0]['wavelength_nm']:.2f} нм")

    ("\nГенерация графиков...")
    (" ", plot_levels())
    (" ", plot_series_spectrum())
    (" ", plot_balmer_detail())
    ("Готово. Откройте *.png в корне проекта.")


if __name__ == "__main__":
    main()
