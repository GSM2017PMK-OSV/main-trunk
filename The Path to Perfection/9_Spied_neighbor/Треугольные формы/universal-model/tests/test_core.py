import numpy as np
import pytest
from universal_model.core import (HilbertSpace, InversionOperator, Omega,
                                  RealityOperator, SefirotStratification)


def test_phi_idempotent():
    phi = RealityOperator.projection(3, 2)
    x = np.array([1, 1, 1], dtype=complex)
    assert np.allclose(phi.apply(phi.apply(x)), phi.apply(x))


def test_phi_rejects_non_idempotent():
    with pytest.raises(ValueError):
        RealityOperator(np.array([[1, 0, 0], [0, 2, 0], [0, 0, 1]], dtype=complex))


def test_inversion_involutive():
    I = InversionOperator.reflection(3)
    x = np.array([1, 2, 3], dtype=complex)
    assert np.allclose(I.apply(I.apply(x)), x)


def test_sefirot_nine():
    s = SefirotStratification()
    assert len(s.strata) == 9
    assert s.is_reachable("S1")
    assert not s.is_reachable("Ω")


def test_omega_dense():
    s = SefirotStratification()
    assert isinstance(s.omega, Omega)
    assert "Ω" in s.closure()


def test_hilbert_dim():
    h = HilbertSpace(dim=3)
    assert h.basis().shape == (3, 3)
