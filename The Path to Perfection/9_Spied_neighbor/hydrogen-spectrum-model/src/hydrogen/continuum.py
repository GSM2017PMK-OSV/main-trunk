"""Континуум: E > 0, фотоионизация.

Сечение фотоионизации с уровня n:
σ_n(ν) ~ (2^9 π^2 / 3) α a0^2 (Ry/(hν))^3 · (1/n^? ) ...
Здесь даётся характерная оценка и порог.
"""

from .constants import A0, ALPHA, E_I_EV


# Порог ионизации с n-го уровня (эВ)
def ionization_threshold_eV(n: int = 1) -> float:
    """Энергия, нужная для ионизации с уровня n."""
    return E_I_EV / n**2


def photon_energy_eV(lambda_nm: float) -> float:
    """E = hc/λ, эВ."""
    return 1239.841984 / lambda_nm


def is_ionization(lambda_nm: float, n: int = 1) -> bool:
    """Ионизирует ли фотон данный уровень."""
    return photon_energy_eV(lambda_nm) >= ionization_threshold_eV(n)


def photoionization_cross_section_m2(n: int, lambda_nm: float) -> float:
    """Грубая оценка сечения фотоионизации с уровня n, м^2."""
    E_ph = photon_energy_eV(lambda_nm)
    E_thr = ionization_threshold_eV(n)
    if E_ph < E_thr:
        return 0.0
    # Характерный масштаб: a0^2 * (E_thr/E_ph)^3 * n^?
    ratio = E_thr / E_ph
    return (2**9 * 3.14159**2 / 3) * ALPHA * A0**2 * ratio**3 / n**5
