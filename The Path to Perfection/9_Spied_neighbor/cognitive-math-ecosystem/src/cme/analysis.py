"""Equilibrium, health conditions, Lyapunov diagnostics."""
from __future__ import annotations
import numpy as np
from .potential import Params, phi, psi, H_target


def equilibrium(A: float, L: float, Ad: float, Ar: float, p: Params
                ) -> dict[str, float]:
    U = phi(A, p)
    V = p.kappa * L / (p.kappa * L + p.rho * A + 1e-12)
    H = H_target(A, p)
    S = psi(Ad, Ar, p)
    return {"F": U, "U": U, "V": V, "H": H, "S": S}


def health_conditions(A: float, L: float, Ad: float, Ar: float, p: Params,
                      Vmin: float = 0.6, Hmin: float | None = None,
                      Smin: float = 0.1) -> dict[str, bool]:
    Hmin = 0.5 * float(np.log(p.K)) if Hmin is None else Hmin
    eq = equilibrium(A, L, Ad, Ar, p)
    return {
        "alpha>gamma": p.alpha > p.gamma,
        "rho*A<kappa*L": p.rho * A < p.kappa * L,
        "lam*A<sigma": p.lam * A < p.sigma,
        "mu<eta": p.mu < p.eta,
        "V>=Vmin": eq["V"] >= Vmin,
        "H>=Hmin": eq["H"] >= Hmin,
        "S>=Smin": eq["S"] >= Smin,
    }


def lyapunov_trace(times: np.ndarray, pots: np.ndarray
                   ) -> dict[str, float]:
    diffs = np.diff(pots)
    return {
        "V_start": float(pots[0]),
        "V_end": float(pots[-1]),
        "V_drop": float(pots[0] - pots[-1]),
        "max_increase": float(np.max(diffs)) if len(diffs) else 0.0,
        "monotone": bool(np.all(diffs <= 1e-9)),
    }
