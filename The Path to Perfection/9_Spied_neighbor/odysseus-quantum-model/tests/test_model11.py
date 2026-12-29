from math import comb
from odysseus.model11 import OdysseusModel11
from odysseus.basis11 import Axiom11


def test_size():
    m = OdysseusModel11()
    assert m.size() == 11
    assert m.n_accept == 4
    assert m.n_reject == 7


def test_n_interpretations():
    m = OdysseusModel11()
    assert m.n_interpretations() == comb(11, 7) == 330


def test_all_interpretations():
    m = OdysseusModel11()
    all_i = m.all_interpretations()
    assert len(all_i) == 330
    for r in all_i:
        assert len(r.accepted) == 4
        assert len(r.rejected) == 7
        assert r.accepted | r.rejected == set(m.basis)


def test_class_distribution():
    m = OdysseusModel11()
    d = m.class_distribution()
    assert d["A"] == 35
    assert d["B"] == 140
    assert d["C"] == 126
    assert d["D"] == 28
    assert d["E"] == 1
    assert sum(d.values()) == 330


def test_select_first_seven():
    m = OdysseusModel11()
    r = m.select(list(m.basis))
    assert len(r.rejected) == 7
    assert r.class_label in {"A", "B"}
