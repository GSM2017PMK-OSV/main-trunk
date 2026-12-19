import numpy as np
import pytest

from thermal_radiation import rust_backend, planck


def test_fallback_works():
    """Обёртка работает даже без Rust."""
    nu = np.array([1e12, 1e13, 1e14])
    B = rust_backend.B_nu(nu, 5778.0)
    B_ref = planck.B_nu(nu, 5778.0)
    assert np.allclose(B, B_ref)


@pytest.mark.skipif(not rust_backend.available(),
                    reason="Rust-расширение не установлено")
def test_rust_matches_numpy():
    nu = np.logspace(9, 15, 1000)
    B_rs = rust_backend.B_nu(nu, 5778.0)
    B_np = planck.B_nu(nu, 5778.0)
    assert np.allclose(B_rs, B_np, rtol=1e-12)


@pytest.mark.skipif(not rust_backend.available(),
                    reason="Rust-расширение не установлено")
def test_rust_wien_shift():
    T = 5778.0
    lam_rs = rust_backend.wien_shift(T)
    from thermal_radiation import wien
    lam_ref = wien.wien_shift(T)
    assert np.isclose(lam_rs, lam_ref, rtol=1e-12)
