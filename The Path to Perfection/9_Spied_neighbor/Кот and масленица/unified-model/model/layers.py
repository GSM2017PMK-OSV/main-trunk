import numpy as np


class Layer1:
    """Молекулярная диссоциация (Овчинников)."""

    def __init__(self, lambda_star: float, eps: float):
        self.lambda_star = lambda_star
        self.eps = eps

    def check(self, lam: float, mu: float, S: float, tol: float = 1e-6) -> bool:
        return abs(lam - self.lambda_star) <= self.eps + tol

    @staticmethod
    def sigma_disc(lam: float) -> float:
        if lam <= 7:
            return 0.95 * (lam / 7) ** 4
        elif lam < 8.28:
            return 1 - 0.3 * (lam - 7)
        elif abs(lam - 8.28) < 1e-9:
            return 0.5
        else:
            return 0.2 * np.exp(-0.1 * (lam - 8.28))

    @staticmethod
    def E_c(D_e: float) -> float:
        return 1.28 * D_e


class Layer2:
    """9D-USTE: топологическое расщепление."""

    def __init__(self, kappa_critical: float, delta_critical: float):
        self.kappa_critical = kappa_critical
        self.delta_critical = delta_critical

    def check(self, lam: float, mu: float, S: float, tol: float = 1e-6) -> bool:
        return mu < self.delta_critical + tol

    def check_curvature(self, d2S_dlam2: float) -> bool:
        return abs(d2S_dlam2) > self.kappa_critical


class Layer3:
    """Kintsugi: термодинамика разрыва."""

    def __init__(self, w: float):
        self.w = w

    def check(self, lam: float, mu: float, S: float, tol: float = 1e-6) -> bool:
        return S > 0 + tol


class Layer4:
    """Orch OR: квантовая когерентность."""

    def __init__(self, lambda_star: float, w: float):
        self.lambda_star = lambda_star
        self.w = w

    def check(self, lam: float, mu: float, S: float, tol: float = 1e-6) -> bool:
        return lam < self.lambda_star + tol


class Layer5:
    """Диссоциация сознания: predictive coding."""

    def __init__(self, Pi_ratio_star: float, w: float):
        self.Pi_ratio_star = Pi_ratio_star
        self.w = w

    def check(self, lam: float, mu: float, S: float, tol: float = 1e-6) -> bool:
        return mu > self.Pi_ratio_star - tol
