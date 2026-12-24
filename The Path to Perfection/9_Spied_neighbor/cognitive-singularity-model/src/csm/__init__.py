"""Cognitive Singularity Model (CSM)."""

from . import simulate
from .analysis import eta_series, lambda_of
from .model import State, derivatives, regime
from .parameters import DEFAULT, Params
from .singularity import critical_surface, find_critical_time

__all__ = [
    "Params",
    "DEFAULT",
    "State",
    "derivatives",
    "regime",
    "simulate",
    "eta_series",
    "lambda_of",
    "find_critical_time",
    "critical_surface",
]
