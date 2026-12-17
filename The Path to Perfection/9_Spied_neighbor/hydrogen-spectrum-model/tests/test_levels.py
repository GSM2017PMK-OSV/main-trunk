import pytest
from hydrogen import energy_level, radius_n, level_l_degeneracy, E_I_EV


def test_ground_state_energy():
    assert energy_level(1) == pytest.approx(-E_I_EV, rel=1e-9)


def test_rydberg_scaling():
    # E_1 / E_4 = 16
    assert energy_level(1) / energy_level(4) == pytest.approx(16.0, rel=1e-9)


def test_radius_scaling():
    assert radius_n(2) / radius_n(1) == pytest.approx(4.0, rel=1e-9)


def test_degeneracy():
    assert level_l_degeneracy(3) == 9


def test_invalid_n():
    with pytest.raises(ValueError):
        energy_level(0)
