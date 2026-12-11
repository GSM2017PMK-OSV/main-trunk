"""Solute transport through the BBB: convection-diffusion-reaction."""

import numpy as np
from .parameters import PhysiologicalParameters


class SoluteTransport:
    """1D radial steady-state transport across capillary wall + tissue."""

    def __init__(self, params: PhysiologicalParameters):
        self.p = params

    def membrane_flux(self, C_blood: float, C_end: float) -> float:
        """J = P (C_blood - C_end) [mol/(m²·s)]."""
        return self.p.P_glucose * (C_blood - C_end)

    def tissue_profile(self, r: np.ndarray, C_wall: float,
                       u_mean: float, R: float | None = None) -> np.ndarray:
        """
        Simplified 1D steady diffusion with consumption:
        D d²C/dr² - u_mean dC/dr - k C = 0
        Solution near wall: C(r) ~ C_wall * exp(-lambda * (r - R))
        where lambda solves D λ² - u λ - k = 0.
        """
        if R is None:
            R = self.p.R0
        D = self.p.D_glucose
        k = self.p.k_metabolism
        disc = u_mean**2 + 4 * D * k
        lam = (-u_mean + np.sqrt(disc)) / (2 * D) if D > 0 else 0.0
        dr = np.maximum(r - R, 0.0)
        return C_wall * np.exp(-lam * dr)

    def effective_permeability(self, R: float | None = None) -> float:
        """P_eff = P_membrane / (1 + P_membrane * R / (2 D)) — series resistance."""
        if R is None:
            R = self.p.R0
        Pm = self.p.P_glucose
        return Pm / (1 + Pm * R / (2 * self.p.D_glucose))
