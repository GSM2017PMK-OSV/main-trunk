"""Обратная задача и метрология."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def apply_psf(signal: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Свёртка с гауссовым PSF."""
    return gaussian_filter1d(signal, sigma=sigma)


def observe(signal: np.ndarray, sigma_psf: float = 2.0, noise_sigma: float = 0.01, seed: int = 0) -> np.ndarray:
    """y = K * I + ε."""
    rng = np.random.default_rng(seed)
    return apply_psf(signal, sigma_psf) + noise_sigma * rng.standard_normal(signal.shape)


def tikhonov_inverse(y: np.ndarray, K: np.ndarray, lam: float) -> np.ndarray:
    """S* = (KᵀK + λI)⁻¹ Kᵀ y."""
    KtK = K.T @ K
    n = KtK.shape[0]
    return np.linalg.solve(KtK + lam * np.eye(n), K.T @ y)


def condition_number(K: np.ndarray) -> float:
    return float(np.linalg.cond(K))


def posterior_variance(A: np.ndarray, sigma_eps: float, sigma_S: float) -> np.ndarray:
    """Σ_S = (AᵀΣ_ε⁻¹A + Σ_S⁻¹)⁻¹."""
    n = A.shape[1]
    return np.linalg.inv(A.T @ A / sigma_eps**2 + np.eye(n) / sigma_S**2)
