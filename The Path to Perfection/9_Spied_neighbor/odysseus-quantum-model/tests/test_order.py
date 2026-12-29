import pytest
from odysseus.basis import Axiom
from odysseus.order import ODYSSEUS_ORDER, precedes, rank, minimal_violation


def test_order_has_7():
    assert len(ODYSSEUS_ORDER) == 7


def test_order_linear():
    ranks = [rank(a) for a in ODYSSEUS_ORDER]
    assert ranks == [0, 1, 2, 3, 4, 5, 6]


def test_precedes_transitive():
    assert precedes(Axiom.R, Axiom.U)
    assert precedes(Axiom.L, Axiom.C)
    assert not precedes(Axiom.U, Axiom.R)


def test_minimal_violation():
    assert minimal_violation({Axiom.U, Axiom.R}) == Axiom.R
    assert minimal_violation({Axiom.M}) == Axiom.M
    with pytest.raises(ValueError):
        minimal_violation(set())
