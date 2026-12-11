"""Coupled solver for the full BBB model."""

import numpy as np
from .parameters import PhysiologicalParameters
from .capillary import CapillaryFlow
from .transport import SoluteTransport
from .astrocyte import AstrocyteDynamics


class CoupledBBBSolver:
    """Time-stepping solver coupling flow, transport and Ca2+ dynamics."""

    def __init__(self, params: PhysiologicalParameters | None = None):
        self.p = params or PhysiologicalParameters()
        self.flow = CapillaryFlow(self.p)
        self.transport = SoluteTransport(self.p)
        self.astro = AstrocyteDynamics(self.p)

    def steady_state(self, glutamate: float = 0.0,
                     C_blood: float = 5.0) -> dict:
        """Compute steady-state quantities for given glutamate input."""
        Ca = self.astro.steady_calcium(glutamate)
        R = self.flow.radius_from_calcium(Ca)
        Q = self.flow.flow_rate(R)
        u_mean = self.flow.mean_velocity(R)

        # Assume endothelium concentration is fraction of blood (BBB restriction)
        C_end = 0.2 * C_blood
        J = self.transport.membrane_flux(C_blood, C_end)
        P_eff = self.transport.effective_permeability(R)

        # Water fluxes
        dPi_osm = 1.0  # normalized osmotic gradient
        J_w_aqp4 = self.astro.aqp4_water_flux(dPi_osm)

        return {
            "Ca": Ca,
            "R": R,
            "Q": Q,
            "u_mean": u_mean,
            "J_solute": J,
            "P_eff": P_eff,
            "J_water_AQP4": J_w_aqp4,
            "tau_wall": self.flow.wall_shear_stress(R),
        }

    def time_series(self, t_end: float = 10.0, dt: float = 0.01,
                    glutamate_func=None) -> dict:
        """Euler integration of Ca2+ ODE; returns arrays."""
        n = int(t_end / dt)
        t = np.linspace(0, t_end, n + 1)
        Ca = np.zeros(n + 1)
        Ca[0] = self.p.Ca_basal

        if glutamate_func is None:
            def glutamate_func(tt):
                return 0.0

        for i in range(n):
            g = glutamate_func(t[i])
            dCa = self.astro.calcium_derivative(Ca[i], g)
            Ca[i + 1] = Ca[i] + dCa * dt

        R = np.array([self.flow.radius_from_calcium(c) for c in Ca])
        Q = np.array([self.flow.flow_rate(r) for r in R])

        return {"t": t, "Ca": Ca, "R": R, "Q": Q}
