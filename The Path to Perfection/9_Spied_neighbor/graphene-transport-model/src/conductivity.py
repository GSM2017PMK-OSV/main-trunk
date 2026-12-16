import numpy as np
from .band_structure import HBAR, V_F

E_CHARGE = 1.602176634e-19
H_PLANCK = 6.62607015e-34

def sigma_graphene(EF, tau):
    """Внутризонная проводимость графена (приближение)."""
    return (2 * E_CHARGE**2 / (np.pi * H_PLANCK)) * (EF * tau / HBAR)

def sigma_min():
    """Минимальная проводимость графена ~ 4e²/(πh)."""
    return 4 * E_CHARGE**2 / (np.pi * H_PLANCK)

def hall_tensor(sigma0, mu_e, B):
    """Тензор проводимости в магнитном поле (классический Холл)."""
    denom = 1.0 + (mu_e * B)**2
    return sigma0 / denom * np.array([[1.0, -mu_e * B],
                                      [mu_e * B, 1.0]])

def graphite_tensor(sigma_par, sigma_perp):
    """Анизотропный тензор графита."""
    return np.diag([sigma_par, sigma_par, sigma_perp])
