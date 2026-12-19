"""Cognitive Singularity Model (CSM)."""

from .parameters import Params, DEFAULT
from .model import State, derivatives, regime
from .integrator import simulate
from .analysis import eta_series, lambda_of
from .singularity import find_critical_time, critical_surface

__all__ = [
    "Params", "DEFAULT", "State", "derivatives", "regime",
    "simulate", "eta_series", "lambda_of",
    "find_critical_time", "critical_surface",
]
