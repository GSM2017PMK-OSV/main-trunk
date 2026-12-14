"""Plasma Arc Rotation — MHD model."""

from .constants import PhysicalConstants, DEFAULT_PLASMA
from .magnetic_field import ToroidalMagnet, DipoleField, ToroidalField
from .lorentz import LorentzForce, lorentz_force_on_curve, azimuthal_force_density
from .mhd import MHDFlow, HartmannFlow
from .rotation import PlasmaArcModel, RotationResult, drag_torque
from .stability import StabilityCriteria

__version__ = "0.1.0"

__all__ = [
    "PhysicalConstants",
    "DEFAULT_PLASMA",
    "ToroidalMagnet",
    "DipoleField",
    "ToroidalField",
    "LorentzForce",
    "lorentz_force_on_curve",
    "azimuthal_force_density",
    "MHDFlow",
    "HartmannFlow",
    "PlasmaArcModel",
    "RotationResult",
    "drag_torque",
    "StabilityCriteria",
]
