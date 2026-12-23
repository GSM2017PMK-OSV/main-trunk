import numpy as np
from plasma_arc.magnetic_field import (DipoleField, ToroidalField,
                                       ToroidalMagnet)


def test_dipole_far_field_decay():
    """На больших расстояниях поле диполя ~ 1/r^3."""
    f = DipoleField(moment=1.0)
    r1, r2 = 1.0, 2.0
    _, _, Bz1 = f.B(0.0, r1)
    _, _, Bz2 = f.B(0.0, r2)
    ratio = Bz1 / Bz2
    assert abs(ratio - 8.0) < 0.1 * 8.0


def test_dipole_symmetry():
    """B(r,z) = B(r,-z) для Bz-компоненты, Br меняет знак."""
    f = DipoleField(moment=1.0)
    Br_p, _, Bz_p = f.B(0.5, 0.5)
    Br_m, _, Bz_m = f.B(0.5, -0.5)
    assert np.isclose(Bz_p, Bz_m)
    assert np.isclose(Br_p, -Br_m)


def test_toroidal_magnet_wrapper():
    m = ToroidalMagnet(moment=0.5, radius=0.02)
    Br, Bphi, Bz = m.B(0.01, 0.0)
    assert np.isfinite(Br) and np.isfinite(Bz)
    assert Bphi == 0.0


def test_toroidal_field_exact():
    tf = ToroidalField(moment_density=1.0, radius=0.02, n_segments=32)
    Br, _, Bz = tf.B(0.01, 0.0)
    assert np.isfinite(Br) and np.isfinite(Bz)
