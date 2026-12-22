import pytest
from hydrogen.fine_structure import energy_dirac_eV, fine_structure_splitting_eV
from hydrogen.dirac import dirac_binding_eV
from hydrogen import E_I_EV


def test_dirac_limit_nonrelativistic():
    # При малых α²/n² → 0, E → -E_I/n²
    n = 1
    E_dirac = dirac_binding_eV(n, 0.5)
    assert E_dirac == pytest.approx(-E_I_EV, rel=1e-4)


def test_fine_splitting_small():
    # Расщепление на ~α² ~ 5e-5 от E_I
    dE = fine_structure_splitting_eV(2, 1)
    assert 0 < dE < 1e-3  # эВ


def test_2p_split_positive():
    assert fine_structure_splitting_eV(3, 2) > 0
