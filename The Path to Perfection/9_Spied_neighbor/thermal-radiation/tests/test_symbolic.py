import pytest

sympy = pytest.importorskip("sympy")

from thermal_radiation import symbolic


def test_stefan_boltzmann_derivation():
    r = symbolic.derive_stefan_boltzmann()
    assert r["match"]


def test_wien_shift_derivation():
    r = symbolic.derive_wien_shift()
    assert r["match"]


def test_rayleigh_jeans_limit():
    assert symbolic.limit_rayleigh_jeans()["ok"]


def test_wien_limit():
    assert symbolic.limit_wien()["ok"]


def test_run_all():
    r = symbolic.run_all()
    assert r["stefan_boltzmann"]["match"]
    assert r["wien_shift"]["match"]
    assert r["rayleigh_jeans_limit"]["ok"]
    assert r["wien_limit"]["ok"]
