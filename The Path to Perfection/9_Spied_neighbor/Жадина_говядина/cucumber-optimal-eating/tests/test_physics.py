import numpy as np
import pytest
from cucumber_model.physics import (
    mass_balance, energy_transfer, entropy_production,
    contamination_dynamics, washing_time,
)


def test_mass_conservation():
    assert mass_balance(0.15, 0.10, 0.05) == pytest.approx(0.0, abs=1e-9)


def test_mass_violation_raises():
    with pytest.raises(ValueError):
        mass_balance(0.10, 0.20, 0.0)


def test_energy_eta_bounds():
    with pytest.raises(ValueError):
        energy_transfer(0.1, 15000, 1.0)
    assert energy_transfer(0.1, 15000, 0.5) == pytest.approx(750.0)


def test_entropy_positive():
    assert entropy_production(100.0, 300.0, 0.01) >= 0


def test_contamination_decay():
    c = contamination_dynamics(10.0, 0.5, 100.0)
    assert c == pytest.approx(0.0, abs=1e-3)


def test_washing_time():
    t = washing_time(10.0, 1.0, 0.5)
    assert t == pytest.approx(np.log(10) / 0.5, rel=1e-6)
