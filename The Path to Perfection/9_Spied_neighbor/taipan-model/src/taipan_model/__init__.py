"""Taipan bite mathematical model (educational)."""

from .parameters import ModelParameters, default_parameters
from .model import simulate, SimulationResult
from .thresholds import death_time, lethal_doses_in_bite

__all__ = [
    "ModelParameters",
    "default_parameters",
    "simulate",
    "SimulationResult",
    "death_time",
    "lethal_doses_in_bite",
]
