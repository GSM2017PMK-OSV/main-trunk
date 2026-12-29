"""Compare '6 of 7', '5 of 9', '4 of 11', and generalized models."""

from dataclasses import dataclass, asdict
from math import comb
from .model import OdysseusModel
from .model9 import OdysseusModel9
from .model11 import OdysseusModel11


@dataclass
class ModelSummary:
    name: str
    basis_size: int
    accept: int
    reject: int
    n_interpretations: int
    log2_interpretations: float
    has_copenhagen: bool
    has_bijection: bool
    class_distribution: dict


def summarize_all() -> list[ModelSummary]:
    from math import log2

    m7 = OdysseusModel()
    m9 = OdysseusModel9()
    m11 = OdysseusModel11()

    return [
        ModelSummary(
            name="6 of 7",
            basis_size=7, accept=6, reject=1,
            n_interpretations=m7.n_interpretations(),
            log2_interpretations=log2(m7.n_interpretations()),
            has_copenhagen=True,
            has_bijection=True,
            class_distribution={"-": 7},
        ),
        ModelSummary(
            name="5 of 9",
            basis_size=9, accept=5, reject=4,
            n_interpretations=m9.n_interpretations(),
            log2_interpretations=log2(m9.n_interpretations()),
            has_copenhagen=False,
            has_bijection=False,
            class_distribution=dict(m9.class_distribution()),
        ),
        ModelSummary(
            name="4 of 11",
            basis_size=11, accept=4, reject=7,
            n_interpretations=m11.n_interpretations(),
            log2_interpretations=log2(m11.n_interpretations()),
            has_copenhagen=False,
            has_bijection=False,
            class_distribution=dict(m11.class_distribution()),
        ),
    ]


def compare_as_dicts() -> list[dict]:
    return [asdict(s) for s in summarize_all()]
