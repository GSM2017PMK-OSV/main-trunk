"""Физические инварианты модели."""
import numpy as np
from .band_structure import HBAR, V_F, GAMMA1

E_CHARGE = 1.602176634e-19

def check_sigma_positive(sigma: float) -> bool:
    return bool(np.isfinite(sigma) and sigma > 0)

def check_power_positive(P: float) -> bool:
    return bool(np.isfinite(P) and P >= 0)

def check_dirac_regime(E: float) -> bool:
    """Дираковское приближение: |E| << gamma1."""
    return bool(abs(E) < 0.1 * GAMMA1)

def check_tau_range(tau: float) -> bool:
    return 1e-16 < tau < 1e-9

def check_temperature(T: float) -> bool:
    return 1.0 < T < 2000.0

def validate_all(EF, T, tau, sigma) -> dict:
    return {
        "sigma_positive": check_sigma_positive(sigma),
        "dirac_regime": check_dirac_regime(EF),
        "tau_range": check_tau_range(tau),
        "temperature": check_temperature(T),
    }
