import numpy as np

HBAR = 1.054571817e-34
V_F = 1.0e6          # m/s
GAMMA1 = 0.39 * 1.602e-19  # J, межслойный параметр графита
M_STAR = GAMMA1 / (2 * V_F**2)

def dirac_dispersion(k: np.ndarray) -> np.ndarray:
    """E = ± ħ v_F |k| (графен)."""
    return HBAR * V_F * np.abs(k)

def dos_graphene(E: np.ndarray) -> np.ndarray:
    """g(E) = 2|E| / (π ħ² v_F²)."""
    return 2 * np.abs(E) / (np.pi * HBAR**2 * V_F**2)

def parabolic_dispersion(k: np.ndarray) -> np.ndarray:
    """E = ħ²k² / 2m* (графит, низкие энергии)."""
    return HBAR**2 * k**2 / (2 * M_STAR)

def dos_graphite(E: np.ndarray) -> np.ndarray:
    """2D параболическая плотность состояний."""
    return M_STAR / (np.pi * HBAR**2) * np.ones_like(E)
