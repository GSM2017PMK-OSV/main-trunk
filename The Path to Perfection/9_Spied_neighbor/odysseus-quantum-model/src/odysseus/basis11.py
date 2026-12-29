"""Extended 11-axiom basis for the '4 of 11' model."""

from enum import Enum
from dataclasses import dataclass


class Axiom11(str, Enum):
    R = "R"; L = "L"; F = "F"; M = "M"; S = "S"; C = "C"; U = "U"
    P = "P"  # Causality
    T = "T"  # Time arrow
    D = "D"  # Determinism
    I = "I"  # Information primacy


BASIS11: tuple[Axiom11, ...] = tuple(Axiom11)

AXIOM11_DESCRIPTIONS = {
    Axiom11.R: ("Realism", "Ontological state λ exists", "metaphysical"),
    Axiom11.L: ("Locality", "P(a|x,y,λ)=P(a|x,λ)", "testable"),
    Axiom11.F: ("Freedom", "x,y ⊥ λ", "metaphysical"),
    Axiom11.M: ("Measurability", "ρ(λ) is a probability measure", "testable"),
    Axiom11.S: ("Factorization", "P(a,b|x,y,λ)=P(a|x,λ)P(b|y,λ)", "testable"),
    Axiom11.C: ("Compositionality", "H_AB = H_A ⊗ H_B", "verified"),
    Axiom11.U: ("Unitarity", "ρ ↦ UρU†", "verified"),
    Axiom11.P: ("Causality", "P(a|x,λ_future)=P(a|x)", "testable"),
    Axiom11.T: ("Time arrow", "Distinguished direction of time", "metaphysical"),
    Axiom11.D: ("Determinism", "λ(t) ↦ λ(t+dt) is a function", "testable"),
    Axiom11.I: ("Information primacy", "State = information; no hidden ontology", "metaphysical"),
}

# Empirical = {C, U, P, D}; metaphysical = {R, L, F, T, I, M, S}
EMPIRICAL_11 = frozenset({Axiom11.C, Axiom11.U, Axiom11.P, Axiom11.D})
METAPHYSICAL_11 = frozenset(BASIS11) - EMPIRICAL_11

ODYSSEUS_ORDER11: tuple[Axiom11, ...] = (
    Axiom11.R, Axiom11.L, Axiom11.F, Axiom11.T, Axiom11.I,
    Axiom11.M, Axiom11.S, Axiom11.C, Axiom11.D, Axiom11.P, Axiom11.U,
)
_RANK11 = {a: i for i, a in enumerate(ODYSSEUS_ORDER11)}


def rank11(a: Axiom11) -> int:
    return _RANK11[a]


def precedes11(a: Axiom11, b: Axiom11) -> bool:
    return _RANK11[a] < _RANK11[b]
