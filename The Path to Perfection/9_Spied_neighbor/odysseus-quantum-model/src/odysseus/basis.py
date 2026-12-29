"""The 7-axiom basis of the Odysseus model."""

from enum import Enum
from dataclasses import dataclass


class Axiom(str, Enum):
    """Seven fundamental axioms. Exactly one is rejected."""
    R = "R"  # Realism: ontological state lambda exists
    L = "L"  # Locality: P(a|x,y,lambda) = P(a|x,lambda)
    F = "F"  # Freedom: x,y independent of lambda
    M = "M"  # Measurability: rho(lambda) is a probability measure
    S = "S"  # Factorization: P(a,b|x,y,lambda) = P(a|x,lambda)P(b|y,lambda)
    C = "C"  # Compositionality: H_AB = H_A ⊗ H_B
    U = "U"  # Unitarity: evolution is pure and reversible


BASIS: tuple[Axiom, ...] = tuple(Axiom)


@dataclass(frozen=True)
class AxiomInfo:
    axiom: Axiom
    name: str
    description: str
    empirical_status: str  # "metaphysical" | "testable" | "verified"


AXIOM_DESCRIPTIONS: dict[Axiom, AxiomInfo] = {
    Axiom.R: AxiomInfo(
        Axiom.R, "Realism",
        "Существует онтологическое состояние λ ∈ Λ, определяющее исходы.",
        "metaphysical",
    ),
    Axiom.L: AxiomInfo(
        Axiom.L, "Locality",
        "P(a|x,y,λ) = P(a|x,λ) — исход не зависит от удалённого выбора.",
        "testable",
    ),
    Axiom.F: AxiomInfo(
        Axiom.F, "Freedom of choice",
        "x, y статистически независимы от λ.",
        "metaphysical",
    ),
    Axiom.M: AxiomInfo(
        Axiom.M, "Measurability",
        "ρ(λ) — вероятностная мера на Λ.",
        "testable",
    ),
    Axiom.S: AxiomInfo(
        Axiom.S, "Factorization",
        "P(a,b|x,y,λ) = P(a|x,λ)·P(b|y,λ).",
        "testable",
    ),
    Axiom.C: AxiomInfo(
        Axiom.C, "Compositionality",
        "Составная система = тензорное произведение: H_AB = H_A ⊗ H_B.",
        "verified",
    ),
    Axiom.U: AxiomInfo(
        Axiom.U, "Unitarity",
        "Эволюция чистая и обратимая: ρ ↦ UρU†.",
        "verified",
    ),
}
