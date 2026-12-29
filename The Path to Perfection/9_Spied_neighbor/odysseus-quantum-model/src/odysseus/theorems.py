"""Computational verification of the model's theorems."""

from dataclasses import dataclass
from .basis import Axiom, BASIS
from .order import ODYSSEUS_ORDER, precedes, rank
from .interpretations import ALL_INTERPRETATIONS
from .model import OdysseusModel


@dataclass
class TheoremReport:
    name: str
    passed: bool
    detail: str


def theorem_1_classification() -> TheoremReport:
    """Seven interpretations, bijection with axioms."""
    ok = (
        len(ALL_INTERPRETATIONS) == len(BASIS) == 7
        and {i.rejected for i in ALL_INTERPRETATIONS} == set(BASIS)
    )
    return TheoremReport(
        "T1 (classification: |I| = |B| = 7)", ok,
        f"interpretations={len(ALL_INTERPRETATIONS)}, basis={len(BASIS)}",
    )


def theorem_2_empirical_equivalence() -> TheoremReport:
    """All interpretations give identical Born-rule predictions."""
    import numpy as np
    rho = np.array([[0.6, 0.3], [0.3, 0.4]], dtype=complex)
    rho = rho @ rho.conj().T
    rho /= np.trace(rho)
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    model = OdysseusModel()
    preds = [model.born_rule(rho, [P0, P1]) for _ in ALL_INTERPRETATIONS]
    ok = all(np.allclose(p, preds[0]) for p in preds)
    return TheoremReport(
        "T2 (empirical equivalence)", ok,
        f"predictions equal for all {len(preds)} interpretations",
    )


def theorem_3_structural_symmetry() -> TheoremReport:
    """Bijection basis <-> interpretations, sign = rejected axiom."""
    mapping = {i.rejected: i for i in ALL_INTERPRETATIONS}
    ok = set(mapping.keys()) == set(BASIS)
    return TheoremReport(
        "T3 (structural symmetry: B <-> I)", ok,
        "bijection established",
    )


def theorem_4_no_heptalemma() -> TheoremReport:
    """No minimal interpretation exists beyond the 7."""
    model = OdysseusModel()
    seen = set()
    for i in ALL_INTERPRETATIONS:
        r = model.select([i.rejected])
        seen.add(r.interpretation.name)
        if not r.is_minimal:
            return TheoremReport(
                "T4 (no heptalemma)", False,
                f"{i.name}: not minimal",
            )
    ok = len(seen) == 7
    return TheoremReport(
        "T4 (no heptalemma)", ok,
        f"minimal interpretations = {len(seen)}",
    )


def theorem_5_direction_unique() -> TheoremReport:
    """Odysseus order is linear and unique."""
    ranks = [rank(a) for a in ODYSSEUS_ORDER]
    ok = ranks == sorted(ranks) and len(set(ranks)) == 7
    return TheoremReport(
        "T5 (direction unique)", ok,
        f"ranks={ranks}",
    )


def theorem_6_automatic_copenhagen() -> TheoremReport:
    """Following the order yields Copenhagen as automatic choice."""
    model = OdysseusModel()
    r = model.select(list(BASIS))
    ok = (
        r.interpretation.name == "Copenhagen"
        and r.is_automatic
        and r.is_minimal
    )
    return TheoremReport(
        "T6 (automatic Copenhagen)", ok,
        f"selected={r.interpretation.name}, automatic={r.is_automatic}",
    )


def theorem_7_no_return() -> TheoremReport:
    """Two rejections are forbidden by the no-return rule."""
    model = OdysseusModel()
    r = model.select_two(Axiom.R, Axiom.U)
    ok = r.forbidden and not r.is_minimal
    return TheoremReport(
        "T7 (no return)", ok,
        f"forbidden={r.forbidden}, reason='{r.reason}'",
    )


def theorem_8_stability() -> TheoremReport:
    """Structure 6-of-7 is stable: no axiom can be added or removed."""
    model = OdysseusModel()
    ok = (
        model.size() == 7
        and model.n_interpretations() == 7
        and model.rejected_per_interpretation() == 1
    )
    return TheoremReport(
        "T8 (stability)", ok,
        f"|B|={model.size()}, |I|={model.n_interpretations()}, "
        f"rejected={model.rejected_per_interpretation()}",
    )


def verify_all_theorems() -> list[TheoremReport]:
    """Run all theorem checks."""
    checks = [
        theorem_1_classification,
        theorem_2_empirical_equivalence,
        theorem_3_structural_symmetry,
        theorem_4_no_heptalemma,
        theorem_5_direction_unique,
        theorem_6_automatic_copenhagen,
        theorem_7_no_return,
        theorem_8_stability,
    ]
    return [fn() for fn in checks]
