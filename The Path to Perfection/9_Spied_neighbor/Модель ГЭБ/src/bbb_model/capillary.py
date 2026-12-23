"""Poiseuille flow in a cerebral capillary."""

import numpy as np

from .parameters import PhysiologicalParameters


class CapillaryFlow:
    """Steady laminar flow of Newtonian blood in a rigid cylinder."""

    def __init__(self, params: PhysiologicalParameters):
        self.p = params

    def radius_from_calcium(self, Ca: float, Ca_basal: float | None = None) -> float:
        """Vasomotor modulation: R increases with Ca²⁺ (vasodilation)."""
        if Ca_basal is None:
            Ca_basal = self.p.Ca_basal
        dilation = 1.0 + 0.1 * np.tanh((Ca - Ca_basal) / Ca_basal)
        return self.p.R0 * dilation

    def flow_rate(self, R: float | None = None) -> float:
        """Q = pi R^4 dP / (8 mu L)."""
        if R is None:
            R = self.p.R0
        return np.pi * R**4 * self.p.dP / (8 * self.p.mu_blood * self.p.L)

    def velocity_profile(self, r: np.ndarray, R: float | None = None) -> np.ndarray:
        """u_z(r) = dP/(4 mu L) * (R^2 - r^2)."""
        if R is None:
            R = self.p.R0
        return self.p.dP / (4 * self.p.mu_blood * self.p.L) * (R**2 - r**2)

    def mean_velocity(self, R: float | None = None) -> float:
        """Mean velocity = Q / (pi R^2)."""
        if R is None:
            R = self.p.R0
        return self.flow_rate(R) / (np.pi * R**2)

    def wall_shear_stress(self, R: float | None = None) -> float:
        """tau_w = 4 mu Q / (pi R^3)."""
        if R is None:
            R = self.p.R0
        Q = self.flow_rate(R)
        return 4 * self.p.mu_blood * Q / (np.pi * R**3)
