import pytest
from hydrogen.zeeman import zeeman_normal_eV, zeeman_anomalous_eV, MU_B
from hydrogen.constants import E_CHARGE
from hydrogen.stark import stark_quadratic_ground_eV


def test_zeeman_mu_b():
    # μ_B ≈ 5.788e-5 эВ/Тл
    mu_B_eV_T = MU_B / E_CHARGE
    assert mu_B_eV_T == pytest.approx(5.788e-5, rel=1e-3)


def test_zeeman_linearity():
    assert zeeman_normal_eV(1, 1.0) == pytest.approx(-zeeman_normal_eV(-1, 1.0), rel=1e-9)


def test_stark_negative():
    # Основное состояние: квадратичный Штарк отрицателен
    assert stark_quadratic_ground_eV(1e5) < 0
