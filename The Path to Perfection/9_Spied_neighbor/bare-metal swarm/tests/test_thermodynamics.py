import pytest
from swarm.thermodynamics import energy_per_token, jitter_ratio, heat_balance


def test_energy_per_token_positive():
    e = energy_per_token(350.0, 166.0)
    assert 2.0 < e < 2.5


def test_energy_zero_tps():
    with pytest.raises(ValueError):
        energy_per_token(350.0, 0.0)


def test_jitter_ratio():
    r = jitter_ratio()
    assert r == 1_000_000 / 50


def test_jitter_zero():
    with pytest.raises(ValueError):
        jitter_ratio(jitter_bare_ns=0)


def test_heat_balance():
    t = heat_balance(350.0, h_area=10.0, t_ambient_c=25.0)
    assert t == 60.0


def test_heat_balance_invalid():
    with pytest.raises(ValueError):
        heat_balance(350.0, h_area=0.0)
