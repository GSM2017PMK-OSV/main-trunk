import pytest
from hydrogen.radial_integrals import radial_integral, count_radial_nodes
from hydrogen.dipole_matrix import radial_dipole
from hydrogen.lifetime import lifetime_2p
from hydrogen.hyperfine import hyperfine_21cm
from hydrogen.continuum import ionization_threshold_eV, photon_energy_eV
from hydrogen.density_of_states import dn_dE_discrete


def test_radial_normalization():
    # ∫ R² r² dr = 1
    val = radial_integral(1, 0, 1, 0, power=0)
    assert val == pytest.approx(1.0, rel=1e-3)


def test_2p_to_1s_dipole():
    # <2p|r|1s> ≠ 0
    assert abs(radial_dipole(2, 1, 1, 0)) > 0


def test_21cm_line():
    h = hyperfine_21cm()
    assert h["frequency_MHz"] == pytest.approx(1420.4, rel=1e-3)
    assert h["wavelength_cm"] == pytest.approx(21.1, rel=1e-3)


def test_ionization_threshold():
    assert ionization_threshold_eV(1) == pytest.approx(13.6, rel=1e-2)
    assert ionization_threshold_eV(2) == pytest.approx(3.4, rel=1e-2)


def test_dos_scaling():
    # dn/dE ∝ |E|^{-3/2}: при E=-1 и E=-4 отношение = 8
    r1 = dn_dE_discrete(-1.0)
    r2 = dn_dE_discrete(-4.0)
    assert r1 / r2 == pytest.approx(8.0, rel=1e-6)


def test_lifetime_2p_ns():
    assert lifetime_2p() == pytest.approx(1.6e-9, rel=0.2)
