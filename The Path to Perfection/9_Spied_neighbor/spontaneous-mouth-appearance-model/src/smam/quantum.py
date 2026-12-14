"""Квантовая когерентность и декогеренция."""
from __future__ import annotations

import numpy as np


def thermal_de_broglie(m: float, T: float, k_B: float = 1.380649e-23, h: float = 6.62607015e-34) -> float:
    return float(h / np.sqrt(2 * np.pi * m * k_B * T))


def decoherence_time(m: float, T: float, gamma: float, hbar: float = 1.054571817e-34, k_B: float = 1.380649e-23) -> float:
    """τ_D = ħ² / (m λ_T² γ k_B T)."""
    lam = thermal_de_broglie(m, T, k_B)
    return float(hbar**2 / (m * lam**2 * gamma * k_B * T))


def purity(rho: np.ndarray) -> float:
    """K = Tr ρ²."""
    return float(np.real(np.trace(rho @ rho)))


def von_neumann_entropy(rho: np.ndarray, k_B: float = 1.380649e-23) -> float:
    evals = np.linalg.eigvalsh(rho)
    evals = evals[evals > 1e-15]
    return float(-k_B * np.sum(evals * np.log(evals)))


def lindblad_step(rho: np.ndarray, H: np.ndarray, Ls: list[np.ndarray], dt: float, hbar: float = 1.054571817e-34) -> np.ndarray:
    """dρ/dt = -i/ħ [H,ρ] + Σ (LρL† - 1/2{L†L, ρ})."""
    commutator = -1j / hbar * (H @ rho - rho @ H)
    dissipator = np.zeros_like(rho, dtype=complex)
    for L in Ls:
        LdL = L.conj().T @ L
        dissipator += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
    return rho + dt * (commutator + dissipator)
