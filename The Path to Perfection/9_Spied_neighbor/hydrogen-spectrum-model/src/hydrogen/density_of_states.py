"""Плотность состояний водорода.

Дискретный спектр: E_n = -E_I / n²,  dn/dE = (1/2) (E_I)^{1/2} |E|^{-3/2}
Непрерывный: ρ(E) ~ (m^{3/2}/(√2 π² ħ³)) E^{1/2} (как свободный электрон)
"""

import math

from .constants import E_I_EV


def dn_dE_discrete(E_eV: float) -> float:
    """dn/dE в дискретном спектре, 1/эВ.

    E < 0; из n = √(E_I/|E|) → dn/dE = (1/2) √(E_I) |E|^{-3/2}.
    """
    if E_eV >= 0:
        raise ValueError("E must be negative (bound state)")
    return 0.5 * math.sqrt(E_I_EV) * abs(E_eV) ** (-1.5)


def cumulative_states_below(E_eV: float) -> float:
    """Число дискретных уровней с энергией > E_eV (то есть |E| < |E_eV|)."""
    if E_eV >= 0:
        return float("inf")
    return math.sqrt(E_I_EV / abs(E_eV))
