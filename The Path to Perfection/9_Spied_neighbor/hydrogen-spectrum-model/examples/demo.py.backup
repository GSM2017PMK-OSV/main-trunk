"""Демонстрация: печать серий и генерация PNG."""
from hydrogen import (
    energy_level, wavelength_nm, all_series,
    balmer_lines,
)
from hydrogen.visuals import plot_levels, plot_series_spectrum, plot_balmer_detail


def main():
    print("=" * 60)
    print("Уровни энергии водорода:")
    for n in range(1, 6):
        print(f"  n={n}: {energy_level(n):8.3f} эВ")

    print("\nСерия Бальмера (k=2):")
    for line in balmer_lines(8):
        print(f"  {line['n']}→2 : {line['wavelength_nm']:7.2f} нм")

    print("\nВсе серии:")
    for name, lines in all_series(n_max=6).items():
        print(f"  {name}: первая линия {lines[0]['wavelength_nm']:.2f} нм")

    print("\nГенерация графиков...")
    print(" ", plot_levels())
    print(" ", plot_series_spectrum())
    print(" ", plot_balmer_detail())
    print("Готово. Откройте *.png в корне проекта.")


if __name__ == "__main__":
    main()
