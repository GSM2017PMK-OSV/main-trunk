"""Контур NP = P: задача выполнена только за полиномиальное время."""
from .certificate import PolyCertificate, ComplexityClass
from .gate import StrictnessGate, StrictnessMode, StrictnessConfig, GateResult
from .solver import PolySolver, SolveResult
from .reduction import Reduction, ReductionRegistry
from .audit import PolyAudit

__all__ = [
    "PolyCertificate", "ComplexityClass",
    "StrictnessGate", "StrictnessMode", "StrictnessConfig", "GateResult",
    "PolySolver", "SolveResult",
    "Reduction", "ReductionRegistry",
    "PolyAudit",
]
