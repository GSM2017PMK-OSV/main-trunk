from math import comb
from odysseus.model9 import OdysseusModel9
from odysseus.basis9 import Axiom9


def test_size():
    m = OdysseusModel9()
    assert m.size() == 9
    assert m.n_accept == 5
    assert m.n_reject == 4


def test_number_of_interpretations():
    m = OdysseusModel9()
    assert m.n_interpretations() == comb(9, 4) == 126


def test_all_interpretations_count():
    m = OdysseusModel9()
    all_i = m.all_interpretations()
    assert len(all_i) == 126
    for r in all_i:
        assert len(r.accepted) == 5
        assert len(r.rejected) == 4
        assert r.accepted | r.rejected == set(m.basis)
        assert not (r.accepted & r.rejected)


def test_class_distribution():
    m = OdysseusModel9()
    dist = m.class_distribution()
    assert dist["A"] == 15
    assert dist["B"] == 60
    assert dist["C"] == 45
    assert dist["D"] == 6
    assert sum(dist.values()) == 126


def test_select_first_four():
    m = OdysseusModel9()
    r = m.select(list(m.basis))
    assert r.rejected == frozenset({
        Axiom9.R, Axiom9.L, Axiom9.F, Axiom9.T
    })
    assert r.class_label == "A"


def test_select_insufficient_candidates():
    import pytest
    m = OdysseusModel9()
    with pytest.raises(ValueError):
        m.select([Axiom9.R, Axiom9.L])
