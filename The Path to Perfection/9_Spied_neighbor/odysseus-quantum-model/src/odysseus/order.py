"""Odysseus order: from metaphysics to experiment."""

from .basis import Axiom

# R ≺ L ≺ F ≺ M ≺ S ≺ C ≺ U
ODYSSEUS_ORDER: tuple[Axiom, ...] = (
    Axiom.R, Axiom.L, Axiom.F, Axiom.M, Axiom.S, Axiom.C, Axiom.U,
)

_RANK: dict[Axiom, int] = {a: i for i, a in enumerate(ODYSSEUS_ORDER)}


def precedes(a: Axiom, b: Axiom) -> bool:
    """True if a comes before b in Odysseus order."""
    return _RANK[a] < _RANK[b]


def rank(a: Axiom) -> int:
    """Position of axiom in Odysseus order (0 = most metaphysical)."""
    return _RANK[a]


def minimal_violation(candidates: set[Axiom]) -> Axiom:
    """Return the first axiom in Odysseus order from the candidate set."""
    if not candidates:
        raise ValueError("Candidate set is empty")
    return min(candidates, key=rank)
