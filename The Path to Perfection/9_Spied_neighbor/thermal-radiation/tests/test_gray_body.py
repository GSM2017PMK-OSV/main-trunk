import numpy as np
import pytest

from thermal_radiation import gray_body, planck


def test_gray_blackbody_equal():
    lam = np.linspace(1e-7, 3e-6, 100)
    B1 = gray_body.B_lambda_gray(lam, 5778.0, epsilon=1.0)
    B2 = planck.B_lambda(lam, 5778.0)
    assert np.allclose(B1, B2)


def test_gray_reduces_energy():
    M1 = gray_body.energy_luminosity_gray(5778.0, epsilon=0.5)
    M0 = gray_body.energy_luminosity_gray(5778.0, epsilon=1.0)
    assert np.isclose(M1, 0.5 * M0)


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        gray_body.B_lambda_gray(5e-7, 3000.0, epsilon=1.5)
