import numpy as np


def solve_ohm_1d(sigma, L, V0, N=100):
    """1D: ∇·(σ∇φ)=0 → φ(x) линейна; J = σ V0/L."""
    x = np.linspace(0, L, N)
    phi = V0 * (1 - x / L)
    E = -np.gradient(phi, x)
    J = sigma * E
    return x, phi, E, J


def power_density(J, E):
    return np.sum(J * E)
