import numpy as np

KB = 1.380649e-23


def fermi_dirac(E, EF, T):
    return 1.0 / (np.exp((E - EF) / (KB * T)) + 1.0)


def relaxation_tau(T, tau0=1e-13, alpha=1.0):
    """Феноменологическое τ(T) ~ τ0 (T0/T)^α."""
    T0 = 300.0
    return tau0 * (T0 / max(T, 1.0)) ** alpha


def collision_term(f, f0, tau):
    return -(f - f0) / tau
