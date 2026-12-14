import numpy as np
import pytest
from plasma_arc.mhd import HartmannFlow
from plasma_arc.utils import magnetic_reynolds, hartmann_number, alfven_speed


def test_hartmann_zero_field_parabolic():
    """При Ha=0 профиль Хартмана → парабола Пуазейля."""
    hf = HartmannFlow(Ha=1e-9)
    y = np.linspace(-1, 1, 11)
    u = hf.velocity_profile(y)
    u_poiseuille = 1 - y**2
    assert np.allclose(u, u_poiseuille, atol=1e-3)


def test_hartmann_profile_flattening():
    """С ростом Ha профиль уплощается (магнитное поле подавляет течение)."""
    y = np.linspace(-1, 1, 11)
    u0 = HartmannFlow(Ha=0.1).velocity_profile(y)
    u1 = HartmannFlow(Ha=10.0).velocity_profile(y)
    assert u1.max() <= u0.max() + 1e-6


def test_alfven_speed_positive():
    assert alfven_speed(B=0.1, rho=1e-2) > 0


def test_magnetic_reynolds_dimensionless():
    Re_m = magnetic_reynolds(U=1.0, L=0.1, sigma=1e3)
    assert 1e-4 < Re_m < 1e4
