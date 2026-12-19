"""Интеграция с Astropy (опционально): единицы, константы, таблицы."""

from __future__ import annotations

try:
    import astropy.units as u
    from astropy import constants as const
    _HAS_ASTROPY = True
except ImportError:  # pragma: no cover
    _HAS_ASTROPY = False

from .constants import h, k, c


def _require_astropy():
    if not _HAS_ASTROPY:
        raise ImportError("Установите astropy: pip install astropy")


def planck_with_units(nu, T):
    """Формула Планка с единицами Astropy.

    nu : Quantity [Гц]
    T  : Quantity [К]
    Возвращает Quantity [Вт·ср⁻¹·м⁻²·Гц⁻¹].
    """
    _require_astropy()
    from . import planck
    nu_hz = nu.to(u.Hz).value if hasattr(nu, "to") else float(nu)
    T_k = T.to(u.K).value if hasattr(T, "to") else float(T)
    B = planck.B_nu(nu_hz, T_k)
    return B * u.W / (u.sr * u.m ** 2 * u.Hz)


def wien_shift_with_units(T):
    """λ_max как Quantity [м]."""
    _require_astropy()
    from . import wien
    T_k = T.to(u.K).value if hasattr(T, "to") else float(T)
    return wien.wien_shift(T_k) * u.m


def stefan_boltzmann_with_units(T):
    """M(T) как Quantity [Вт/м²]."""
    _require_astropy()
    from . import stefan_boltzmann
    T_k = T.to(u.K).value if hasattr(T, "to") else float(T)
    return stefan_boltzmann.energy_luminosity(T_k) * u.W / u.m ** 2


def compare_constants():
    """Сравнивает константы пакета с Astropy."""
    _require_astropy()
    return {
        "h": (h, float(const.h.value), const.h.unit),
        "k": (k, float(const.k_B.value), const.k_B.unit),
        "c": (c, float(const.c.value), const.c.unit),
    }
