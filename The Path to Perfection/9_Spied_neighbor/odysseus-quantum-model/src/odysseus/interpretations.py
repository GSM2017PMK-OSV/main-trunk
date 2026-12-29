"""Seven interpretations — one per rejected axiom."""

from dataclasses import dataclass
from .basis import Axiom, BASIS


@dataclass(frozen=True)
class Interpretation:
    name: str
    rejected: Axiom
    accepted: frozenset[Axiom]
    description: str
    physical_status: str  # "standard" | "alternative" | "speculative" | "metaphysical"

    @property
    def rejected_set(self) -> frozenset[Axiom]:
        return frozenset({self.rejected})

    def __post_init__(self):
        if self.accepted != frozenset(BASIS) - self.rejected_set:
            raise ValueError(
                f"{self.name}: accepted must equal BASIS minus rejected"
            )


def _make(name, rejected, description, status) -> Interpretation:
    return Interpretation(
        name=name,
        rejected=rejected,
        accepted=frozenset(BASIS) - {rejected},
        description=description,
        physical_status=status,
    )


COPENHAGEN = _make(
    "Copenhagen", Axiom.R,
    "Нет скрытых переменных; волновая функция — полное описание.",
    "standard",
)

BOHM = _make(
    "De Broglie–Bohm", Axiom.L,
    "Скрытые переменные есть, но нелокальные.",
    "alternative",
)

SUPERDETERMINISM = _make(
    "Superdeterminism", Axiom.F,
    "Выборы экспериментатора коррелированы с λ.",
    "speculative",
)

QBISM = _make(
    "QBism", Axiom.M,
    "Вероятности субъективны; нет единой меры на Λ.",
    "alternative",
)

MWI = _make(
    "Many-Worlds", Axiom.S,
    "Ветвление нарушает факторизацию по λ.",
    "alternative",
)

PR_BOXES = _make(
    "PR-boxes / superquantum", Axiom.C,
    "Несепарабельные корреляции; H_AB ≠ H_A ⊗ H_B.",
    "speculative",
)

GRW = _make(
    "GRW / objective collapse", Axiom.U,
    "Неунитарная эволюция с объективным коллапсом.",
    "alternative",
)

ALL_INTERPRETATIONS: tuple[Interpretation, ...] = (
    COPENHAGEN, BOHM, SUPERDETERMINISM, QBISM, MWI, PR_BOXES, GRW,
)
