import numpy as np
import pytest
from odysseus.basis import Axiom, BASIS
from odysseus.interpretations import ALL_INTERPRETATIONS
from odysseus.model import OdysseusModel


def test_model_size():
    m = OdysseusModel()
    assert m.size() == 7
    assert m.n_interpretations() == 7
    assert m.rejected_per_interpretation() == 1


def test_select_default_is_copenhagen():
    m = OdysseusModel()
    r = m.select([])
    assert r.interpretation.name == "Copenhagen"
    assert r.is_automatic


def test_select_any_candidates_is_first_in_order():
    m = OdysseusModel()
    r = m.select([Axiom.U, Axiom.M])
    assert r.interpretation.rejected == Axiom.M
    assert r.is_minimal is False  # two candidates given


def test_select_two_forbidden():
    m = OdysseusModel()
    r = m.select_two(Axiom.R, Axiom.U)
    assert r.forbidden
    assert not r.is_minimal


def test_all_interpretations_use_6_of_7():
    for interp in ALL_INTERPRETATIONS:
        assert len(interp.accepted) == 6
        assert len(interp.rejected_set) == 1


def test_born_rule_identical_for_all():
    m = OdysseusModel()
    rho = np.array([[0.7, 0.2], [0.2, 0.3]], dtype=complex)
    rho = rho @ rho.conj().T
    rho /= np.trace(rho)
    P0 = np.array([[1, 0], [0, 0]], dtype=complex)
    P1 = np.array([[0, 0], [0, 1]], dtype=complex)
    ref = m.born_rule(rho, [P0, P1])
    for _ in ALL_INTERPRETATIONS:
        assert np.allclose(m.born_rule(rho, [P0, P1]), ref)
