"""Сверхтонкая структура: спин-спин (e-p) взаимодействие.

Линия 21 см: переход F=1 -> F=0 основного состояния.
Частота: ν_21 = (8/3) α² g_p (m_e/m_p) c R_∞ / n³
"""
from .constants import (
    ALPHA, M_E, M_P, C_LIGHT, R_H, H_PLANCK,
)

G_P = 5.5856946893  # g-фактор протона


def hyperfine_splitting_Hz(n: int = 1) -> float:
    """Расщепление сверхтонкой структуры основного состояния, Гц."""
    return (8.0 / 3.0) * ALPHA**2 * G_P * (M_E / M_P) * C_LIGHT * R_H / n**3


def hyperfine_wavelength_nm(n: int = 1) -> float:
    """Длина волны сверхтонкого перехода."""
    nu = hyperfine_splitting_Hz(n)
    return C_LIGHT / nu * 1e9


def hyperfine_21cm() -> dict:
    """Классическая линия 21 см."""
    nu = hyperfine_splitting_Hz(1)
    lam = hyperfine_wavelength_nm(1)
    return {"frequency_MHz": nu / 1e6, "wavelength_cm": lam / 10.0}
