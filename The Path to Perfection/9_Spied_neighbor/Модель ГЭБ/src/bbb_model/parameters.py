"""Physiological parameters for the BBB model."""

from dataclasses import dataclass


@dataclass
class PhysiologicalParameters:
    """Typical values for cerebral capillary and astrocyte."""

    # --- Capillary geometry & blood ---
    R0: float = 3.0e-6          # resting capillary radius [m]
    L: float = 100e-6           # capillary length [m]
    mu_blood: float = 3.5e-3    # blood viscosity [Pa·s]
    dP: float = 400.0           # pressure drop [Pa]

    # --- Solute transport ---
    D_glucose: float = 6.0e-10  # diffusion coeff in tissue [m²/s]
    P_glucose: float = 1.0e-6   # membrane permeability [m/s]
    k_metabolism: float = 1.0e-3  # consumption rate [1/s]

    # --- Water & osmotic ---
    Lp_endothelium: float = 1.0e-12  # hydraulic conductivity [m/(Pa·s)]
    sigma_albumin: float = 0.95      # reflection coefficient
    dPi_albumin: float = 25.0        # oncotic pressure difference [mmHg→Pa]

    # --- AQP4 ---
    N_AQP4: float = 1.0e12      # channel density per m²
    p_f: float = 1.0e-13        # single-channel osmotic permeability [m³/s]
    V_w: float = 1.8e-5         # molar volume of water [m³/mol]

    # --- Ca2+ dynamics ---
    Ca_basal: float = 100e-9    # basal astrocytic Ca2+ [M]
    tau_Ca: float = 2.0         # decay time constant [s]
    k_release: float = 1.0e-6   # release gain
    k_uptake: float = 0.5       # uptake rate [1/s]

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}
