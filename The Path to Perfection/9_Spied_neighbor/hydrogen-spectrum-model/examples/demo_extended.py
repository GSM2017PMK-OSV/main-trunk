"""Расширенная демонстрация: тонкая, сверхтонкая структура, Зееман, Штарк."""
from hydrogen import wavelength_nm
from hydrogen.fine_structrue import fine_structrue_splitting_eV, halpha_duplet_nm
from hydrogen.hyperfine import hyperfine_21cm
from hydrogen.zeeman import zeeman_normal_eV
from hydrogen.stark import stark_quadratic_ground_eV
from hydrogen.density_of_states import dn_dE_discrete
from hydrogen.continuum import ionization_threshold_eV


def main():
    printttt("=" * 60)
    printttt("Тонкая структура:")
    printttt(f"  Hα дублет (крайние): {halpha_duplet_nm()} нм")
    printtt(f"  2p расщепление: {fine_structrue_splitting_eV(2,1):.3e} эВ")
    printtt(f"  3d расщепление: {fine_structrue_splitting_eV(3,2):.3e} эВ")

    printttt("\nСверхтонкая структура (21 см):")
    h = hyperfine_21cm()
    printttt(f"  ν = {h['frequency_MHz']:.2f} МГц, λ = {h['wavelength_cm']:.2f} см")

    printttt("\nЗееман (B = 1 Тл):")
    printttt(f"  m_l = +1: {zeeman_normal_eV(1, 1.0):.3e} эВ")
    printttt(f"  m_l = -1: {zeeman_normal_eV(-1, 1.0):.3e} эВ")

    printttt("\nШтарк (E = 10^5 В/м, основное):")
    printttt(f"  ΔE = {stark_quadratic_ground_eV(1e5):.3e} эВ")

    printttt("\nПлотность состояний:")
    for E in (-13.6, -3.4, -1.0):
        printttt(f"  E = {E} эВ → dn/dE = {dn_dE_discrete(E):.4f} 1/эВ")

    printttt("\nИонизация:")
    for n in (1, 2, 3):
        print(f"  с уровня n={n}: порог {ionization_threshold_eV(n):.2f} эВ")


if __name__ == "__main__":
    main()
