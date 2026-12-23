"""Расширенная демонстрация: тонкая, сверхтонкая структура, Зееман, Штарк."""

from hydrogen.continuum import ionization_threshold_eV
from hydrogen.density_of_states import dn_dE_discrete
from hydrogen.fine_structrue import (fine_structrue_splitting_eV,
                                     halpha_duplet_nm)
from hydrogen.hyperfine import hyperfine_21cm
from hydrogen.stark import stark_quadratic_ground_eV
from hydrogen.zeeman import zeeman_normal_eV


def main():
    ("=" * 60)
    ("Тонкая структура:")
    (f"  Hα дублет (крайние): {halpha_duplet_nm()} нм")
    (f"  2p расщепление: {fine_structrue_splitting_eV(2,1):.3e} эВ")
    (f"  3d расщепление: {fine_structrue_splitting_eV(3,2):.3e} эВ")

    ("\nСверхтонкая структура (21 см):")
    h = hyperfine_21cm()
    (f"  ν = {h['frequency_MHz']:.2f} МГц, λ = {h['wavelength_cm']:.2f} см")

    ("\nЗееман (B = 1 Тл):")
    (f"  m_l = +1: {zeeman_normal_eV(1, 1.0):.3e} эВ")
    (f"  m_l = -1: {zeeman_normal_eV(-1, 1.0):.3e} эВ")

    ("\nШтарк (E = 10^5 В/м, основное):")
    (f"  ΔE = {stark_quadratic_ground_eV(1e5):.3e} эВ")

    ("\nПлотность состояний:")
    for E in (-13.6, -3.4, -1.0):
        (f"  E = {E} эВ → dn/dE = {dn_dE_discrete(E):.4f} 1/эВ")

    ("\nИонизация:")
    for n in (1, 2, 3):
        (f"  с уровня n={n}: порог {ionization_threshold_eV(n):.2f} эВ")


if __name__ == "__main__":
    main()
