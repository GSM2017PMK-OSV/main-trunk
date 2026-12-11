"""Astrocyte dynamics: water flux via AQP4 and Ca2+ signalling."""

import numpy as np
from .parameters import PhysiologicalParameters


class AstrocyteDynamics:
    """Starling flux + AQP4 water transport + Ca2+ ODE."""

    def __init__(self, params: PhysiologicalParameters):
        self.p = params

    def starling_flux(self, dP: float, dPi: float,
                      Lp: float | None = None,
                      sigma: float | None = None) -> float:
        """J_v = Lp (dP - sigma * dPi)."""
        if Lp is None:
            Lp = self.p.Lp_endothelium
        if sigma is None:
            sigma = self.p.sigma_albumin
        return Lp * (dP - sigma * dPi)

    def aqp4_water_flux(self, dPi_osm: float,
                        N: float | None = None) -> float:
        """J_w = N * p_f * V_w * dPi_osm."""
        if N is None:
            N = self.p.N_AQP4
        return N * self.p.p_f * self.p.V_w * dPi_osm

    def calcium_derivative(self, Ca: float, glutamate: float) -> float:
        """dCa/dt = k_release * glutamate - (Ca - Ca_basal)/tau."""
        release = self.p.k_release * glutamate
        decay = (Ca - self.p.Ca_basal) / self.p.tau_Ca
        return release - decay

    def steady_calcium(self, glutamate: float) -> float:
        """Ca_ss = Ca_basal + k_release * tau * glutamate."""
        return self.p.Ca_basal + self.p.k_release * self.p.tau_Ca * glutamate
