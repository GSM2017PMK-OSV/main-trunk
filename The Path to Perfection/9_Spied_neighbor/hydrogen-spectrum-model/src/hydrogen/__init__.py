"""Hydrogen line spectrum model — full mathematical implementation."""

from .constants import (ALPHA, C_LIGHT, E_CHARGE, E_I_EV, EPS0, H_PLANCK, M_E,
                        M_P, MU, R_H, R_INF)
from .levels import energy_level, level_l_degeneracy, radius_n
from .series import (SERIES, all_series, series_lines, wavelength,
                     wavelength_nm, wavenumber)
from .transitions import allowed_transition, einstein_A, series_intensity

__all__ = [
    "E_I_EV",
    "R_H",
    "R_INF",
    "H_PLANCK",
    "C_LIGHT",
    "E_CHARGE",
    "EPS0",
    "M_E",
    "M_P",
    "MU",
    "ALPHA",
    "energy_level",
    "radius_n",
    "level_l_degeneracy",
    "wavenumber",
    "wavelength",
    "wavelength_nm",
    "series_lines",
    "SERIES",
    "all_series",
    "allowed_transition",
    "einstein_A",
    "series_intensity",
]
__version__ = "0.1.0"
