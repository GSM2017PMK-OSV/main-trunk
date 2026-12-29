from math import comb
import pytest
from odysseus.general import GeneralizedModel
from odysseus.basis import Axiom


def test_6_of_7():
    m = GeneralizedModel(tuple(Axiom), k=6)
    assert m.n == 7
    assert m.n_reject == 1
    assert m.n_interpretations() == comb(7, 1) == 7


def test_5_of_9():
    basis = tuple(f"A{i}" for i in range(9))
    m = GeneralizedModel(basis, k=5)
    assert m.n_interpretations() == comb(9, 4) == 126


def test_4_of_11():
    basis = tuple(f"A{i}" for i in range(11))
    m = GeneralizedModel(basis, k=4)
    assert m.n_interpretations() == comb(11, 7) == 330


def test_invalid_k():
    with pytest.raises(ValueError):
        GeneralizedModel(("a", "b"), k=5)
    with pytest.raises(ValueError):
        GeneralizedModel(("a", "b"), k=-1)


def test_entropy_monotone():
    basis = tuple(f"A{i}" for i in range(9))
    m1 = GeneralizedModel(basis, k=8)
    m2 = GeneralizedModel(basis, k=5)
    assert m2.entropy() > m1.entropy()


def test_growth_table():
    basis = tuple(f"A{i}" for i in range(11))
    m = GeneralizedModel(basis, k=4)
    table = m.growth_table()
    assert len(table) == 9
    assert table[0]["n"] == 7
    assert table[-1]["n"] == 15
    assert all(t["interpretations"] > 0 for t in table)
