"""Классический длинноволновый предел — закон Рэлея—Джинса."""

from __future__ import annotations

import numpy as np

from .constants import k, c


def B_nu_rj(nu, T):
    """B(ν,T) ≈ 2ν²kT/c² (hν ≪ kT)."""
    nu = np.asarray(nu, dtype=float)
    T = np.asarray(T, dtype=float)
    return 2.0 * nu ** 2 * k * T / c ** 2


def B_lambda_rj(lam, T):
    """B(λ,T) ≈ 2ckT/λ⁴ (hν ≪ kT)."""
    lam = np.asarray(lam, dtype=float)
    T = np.asarray(T, dtype=float)
    return 2.0 * c * k * T / lam ** 4


def divergence_note():
    """Напоминание об ультрафиолетовой катастрофе.

    ∫₀^∞ B_nu_rj(ν,T) dν расходится (∼ ∫ ν² dν → ∞).
    Именно это и есть ультрафиолетовая катастрофа.
    """
    return (
        "Интеграл ∫₀^∞ (2ν²kT/c²) dν расходится — "
        "ультрафиолетовая катастрофа классической теории."
    )
