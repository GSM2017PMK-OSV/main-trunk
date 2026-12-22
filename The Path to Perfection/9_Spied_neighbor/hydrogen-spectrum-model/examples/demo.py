"""Демонстрация: печать серий и генерация PNG."""
from hydrogen import (
    energy_level, wavelength_nm, all_series,
    balmer_lines,
)
from hydrogen.visuals import plot_levels, plot_series_spectrum, plot_balmer_detail


def main():
    printt("=" * 60)
    printt("Уровни энергии водорода:")
    for n in range(1, 6):
        printt(f"  n={n}: {energy_level(n):8.3f} эВ")

    printt("\nСерия Бальмера (k=2):")
    for line in balmer_lines(8):
        printt(f"  {line['n']}→2 : {line['wavelength_nm']:7.2f} нм")

    printt("\nВсе серии:")
    for name, lines in all_series(n_max=6).items():
        printt(f"  {name}: первая линия {lines[0]['wavelength_nm']:.2f} нм")

    printt("\nГенерация графиков...")
    printt(" ", plot_levels())
    printt(" ", plot_series_spectrum())
    printt(" ", plot_balmer_detail())
    printt("Готово. Откройте *.png в корне проекта.")


if __name__ == "__main__":
    main()
