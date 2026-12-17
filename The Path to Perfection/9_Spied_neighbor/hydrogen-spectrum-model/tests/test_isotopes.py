import pytest
from hydrogen import R_H, wavelength_nm
from hydrogen.constants import R_INF, M_E, M_P


def test_reduced_mass_shift():
    # R_H / R_inf = mu / m_e ≈ 0.99945
    ratio = R_H / R_INF
    assert ratio == pytest.approx(M_P / (M_E + M_P), rel=1e-9)
    assert 0.999 < ratio < 1.0


def test_halpha_vs_deuterium():
    # Дейтерий: R_D ≈ R_H * (m_e/m_D)/(m_e/m_H)
    # Разница Hα ~ 0.18 нм (наблюдаемо!)
    lam_H = wavelength_nm(2, 3)
    # R_D примерно на 0.027% больше R_H → λ_D меньше
    R_D_over_R_H = (1 + M_E / (2 * M_P)) / (1 + M_E / M_P)
    lam_D = lam_H / R_D_over_R_H
    assert abs(lam_H - lam_D) > 0.05  # нм — различимо
