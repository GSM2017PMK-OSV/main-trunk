"""Compare '6 of 7' and '5 of 9' models."""

from dataclasses import dataclass
from .model import OdysseusModel
from .model9 import OdysseusModel9


@dataclass
class Comparison:
    model: str
    basis_size: int
    accept: int
    reject: int
    n_interpretations: int
    has_copenhagen: bool
    has_bijection: bool
    class_distribution: dict | None


def compare_models() -> list[Comparison]:
    m7 = OdysseusModel()
    m9 = OdysseusModel9()

    has_copenhagen_7 = any(
        i.name == "Copenhagen" for i in m7.interpretations
    )
    has_copenhagen_9 = any(
        r.accepted == frozenset(m9.basis) - {__import__("odysseus.basis9", fromlist=["Axiom9"]).Axiom9.R}
        for r in m9.all_interpretations()
    )

    return [
        Comparison(
            model="6 of 7",
            basis_size=7,
            accept=6,
            reject=1,
            n_interpretations=m7.n_interpretations(),
            has_copenhagen=has_copenhagen_7,
            has_bijection=True,
            class_distribution=None,
        ),
        Comparison(
            model="5 of 9",
            basis_size=9,
            accept=5,
            reject=4,
            n_interpretations=m9.n_interpretations(),
            has_copenhagen=has_copenhagen_9,
            has_bijection=False,
            class_distribution=dict(m9.class_distribution()),
        ),
    ]
