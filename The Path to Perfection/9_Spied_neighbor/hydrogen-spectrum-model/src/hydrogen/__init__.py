"""Hydrogen line spectrum model — full mathematical implementation."""
from .constants import (
    E_I_EV, R_H, R_INF, H_PLANCK, C_LIGHT, E_CHARGE,
    EPS0, M_E, M_P, MU, ALPHA,
)
from .levels import energy_level, radius_n, level_l_degeneracy
from .series import (
    wavenumber, wavelength, wavelength_nm,
    series_lines, SERIES, all_series,
)
from .transitions import (
    allowed_transition, einstein_A, series_intensity,
)

__all__ = [
    "E_I_EV", "R_H", "R_INF", "H_PLANCK", "C_LIGHT", "E_CHARGE",
    "EPS0", "M_E", "M_P", "MU", "ALPHA",
    "energy_level", "radius_n", "level_l_degeneracy",
    "wavenumber", "wavelength", "wavelength_nm",
    "series_lines", "SERIES", "all_series",
    "allowed_transition", "einstein_A", "series_intensity",
]
__version__ = "0.1.0"
