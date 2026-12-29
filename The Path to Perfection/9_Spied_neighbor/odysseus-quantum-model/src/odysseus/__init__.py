"""Odysseus Quantum Model — meta-model of quantum interpretations (6 of 7)."""

from .basis import Axiom, BASIS, AXIOM_DESCRIPTIONS
from .order import ODYSSEUS_ORDER, precedes, minimal_violation
from .interpretations import (
    Interpretation,
    ALL_INTERPRETATIONS,
    COPENHAGEN,
    BOHM,
    SUPERDETERMINISM,
    QBISM,
    MWI,
    PR_BOXES,
    GRW,
)
from .model import OdysseusModel, ModelResult
from .theorems import verify_all_theorems

__version__ = "0.1.0"
__all__ = [
    "Axiom", "BASIS", "AXIOM_DESCRIPTIONS",
    "ODYSSEUS_ORDER", "precedes", "minimal_violation",
    "Interpretation", "ALL_INTERPRETATIONS",
    "COPENHAGEN", "BOHM", "SUPERDETERMINISM",
    "QBISM", "MWI", "PR_BOXES", "GRW",
    "OdysseusModel", "ModelResult", "verify_all_theorems",
]
