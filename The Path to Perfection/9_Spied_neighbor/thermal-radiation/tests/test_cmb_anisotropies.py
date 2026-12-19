import numpy as np
import pytest

camb = pytest.importorskip("camb")

from thermal_radiation import cmb_anisotropies


def test_acoustic_peak_first():
    pos = cmb_anisotropies.first_peak_position()
    assert 200 < pos < 250


def test_acoustic_peaks_increasing():
    peaks = cmb_anisotropies.acoustic_peak_positions(5)
    assert peaks == sorted(peaks)


def test_transfer_function_limits():
    assert cmb_anisotropies.transfer_function_k(0.0) == 1.0
    assert cmb_anisotropies.transfer_function_k(1e3) < 0.01


def test_matter_power_spectrum_positive():
    k = np.logspace(-3, 1, 100)
    P = cmb_anisotropies.matter_power_spectrum(k)
    assert np.all(P > 0)


@pytest.mark.slow
def test_angular_power_spectrum_camb():
    res = cmb_anisotropies.angular_power_spectrum(lmax=500)
    assert len(res["ell"]) > 100
    assert np.max(res["Cl_TT"]) > 0
