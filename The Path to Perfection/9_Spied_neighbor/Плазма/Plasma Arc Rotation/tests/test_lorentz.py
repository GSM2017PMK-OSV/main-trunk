import numpy as np
import pytest
from plasma_arc.magnetic_field import DipoleField
from plasma_arc.lorentz import azimuthal_force_density, lorentz_force_on_curve


def test_azimuthal_force_zero_when_parallel():
    """Если J || B, то сила Лоренца = 0."""
    J_r, J_z = 0.0, 1.0
    B_r, B_z = 0.0, 1.0
    assert azimuthal_force_density(J_r, J_z, B_r, B_z) == 0.0


def test_azimuthal_force_sign():
    """Знак f_phi = Jz*Br - Jr*Bz."""
    assert azimuthal_force_density(0.0, 1.0, 1.0, 0.0) == 1.0
    assert azimuthal_force_density(1.0, 0.0, 0.0, 1.0) == -1.0


def test_lorentz_force_on_straight_wire():
    """Проверка силы на прямой провод в однородном поле (аналитически)."""
    # B = (0, 0, Bz) однородно, провод вдоль x
    class UniformB:
        def __call__(self, x, y, z):
            return (0.0, 0.0, 1.0)
        def B(self, x, y, z):
            return self(0, 0, 0)

    curve = lambda t: np.array([t, 0.0, 0.0])
    res = lorentz_force_on_curve(curve, current=1.0, field=UniformB(),
                                  n_samples=100)
    # F = I * L × B = 1 * (1,0,0) × (0,0,1) = (0,-1,0)
    assert abs(res.F_total[1] + 1.0) < 0.1
