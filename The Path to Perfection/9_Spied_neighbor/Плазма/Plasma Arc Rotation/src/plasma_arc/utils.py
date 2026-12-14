"""Утилиты: безразмерные критерии, оценка параметров."""

import numpy as np


def magnetic_reynolds(U, L, sigma, mu0=4e-7 * np.pi):
    """Re_m = mu0 * sigma * U * L."""
    return mu0 * sigma * U * L


def hartmann_number(B, L, sigma, eta):
    """Ha = B * L * sqrt(sigma / eta)."""
    return B * L * np.sqrt(sigma / eta)


def rossby_number(U, omega, L):
    """Ro = U / (omega * L)."""
    return U / (omega * L)


def stewart_number(B, L, sigma, rho, U):
    """N = sigma * B^2 * L / (rho * U)."""
    return sigma * B**2 * L / (rho * U)


def alfven_speed(B, rho, mu0=4e-7 * np.pi):
    """v_A = B / sqrt(mu0 * rho)."""
    return B / np.sqrt(mu0 * rho)
