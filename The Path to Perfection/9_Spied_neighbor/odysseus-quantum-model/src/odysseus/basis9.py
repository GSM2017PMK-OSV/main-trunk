"""Extended 9-axiom basis for the '5 of 9' model."""

from enum import Enum
from dataclasses import dataclass
from .basis import Axiom as Axiom7, BASIS as BASIS7


class Axiom9(str, Enum):
    """Nine axioms: 7 original + P (causality) + T (time arrow)."""
    R = "R"
    L = "L"
    F = "F"
    M = "M"
    S = "S"
    C = "C"
    U = "U"
    P = "P"  # Causality: no influence from future
    T = "T"  # Time arrow: distinguished direction of time


BASIS9: tuple[Axiom9, ...] = tuple(Axiom9)

AXIOM9_DESCRIPTIONS = {
    Axiom9.R: ("Realism", "Ontological state λ exists", "metaphysical"),
    Axiom9.L: ("Locality", "P(a|x,y,λ)=P(a|x,λ)", "testable"),
    Axiom9.F: ("Freedom", "x,y ⊥ λ", "metaphysical"),
    Axiom9.M: ("Measurability", "ρ(λ) is a probability measure", "testable"),
    Axiom9.S: ("Factorization", "P(a,b|x,y,λ)=P(a|x,λ)P(b|y,λ)", "testable"),
    Axiom9.C: ("Compositionality", "H_AB = H_A ⊗ H_B", "verified"),
    Axiom9.U: ("Unitarity", "ρ ↦ UρU†", "verified"),
    Axiom9.P: ("Causality", "P(a|x,λ_future)=P(a|x)", "testable"),
    Axiom9.T: ("Time arrow", "Distinguished direction of time", "metaphysical"),
}


# Odysseus order for 9 axioms
ODYSSEUS_ORDER9: tuple[Axiom9, ...] = (
    Axiom9.R, Axiom9.L, Axiom9.F, Axiom9.T,
    Axiom9.M, Axiom9.S, Axiom9.C, Axiom9.P, Axiom9.U,
)

_RANK9 = {a: i for i, a in enumerate(ODYSSEUS_ORDER9)}


def rank9(a: Axiom9) -> int:
    return _RANK9[a]


def precedes9(a: Axiom9, b: Axiom9) -> bool:
    return _RANK9[a] < _RANK9[b]
