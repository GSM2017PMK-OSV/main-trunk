"""Контур NP = P: задача выполнена только за полиномиальное время."""

from .audit import PolyAudit
from .certificate import ComplexityClass, PolyCertificate
from .gate import GateResult, StrictnessConfig, StrictnessGate, StrictnessMode
from .reduction import Reduction, ReductionRegistry
from .solver import PolySolver, SolveResult

__all__ = [
    "PolyCertificate",
    "ComplexityClass",
    "StrictnessGate",
    "StrictnessMode",
    "StrictnessConfig",
    "GateResult",
    "PolySolver",
    "SolveResult",
    "Reduction",
    "ReductionRegistry",
    "PolyAudit",
]
