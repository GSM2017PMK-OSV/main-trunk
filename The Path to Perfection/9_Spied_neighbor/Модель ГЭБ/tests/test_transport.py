import numpy as np
import pytest
from bbb_model.transport import SoluteTransport


@pytest.mark.unit
def test_flux_zero_when_equal_concentrations(default_params):
    st = SoluteTransport(default_params)
    assert st.membrane_flux(5.0, 5.0) == pytest.approx(0.0)


@pytest.mark.unit
def test_flux_direction_blood_to_tissue(default_params):
    st = SoluteTransport(default_params)
    assert st.membrane_flux(10.0, 2.0) > 0


@pytest.mark.unit
def test_flux_linear_in_gradient(default_params):
    st = SoluteTransport(default_params)
    J1 = st.membrane_flux(10.0, 5.0)
    J2 = st.membrane_flux(10.0, 0.0)
    assert J2 == pytest.approx(2 * J1)


@pytest.mark.unit
def test_tissue_profile_decays(default_params):
    st = SoluteTransport(default_params)
    R = default_params.R0
    r = np.array([R, R + 1e-6, R + 5e-6])
    C = st.tissue_profile(r, C_wall=1.0, u_mean=1e-4, R=R)
    assert C[0] == pytest.approx(1.0)
    assert C[1] < C[0]
    assert C[2] < C[1]


@pytest.mark.unit
def test_effective_permeability_bounded(default_params):
    st = SoluteTransport(default_params)
    P_eff = st.effective_permeability()
    assert 0 < P_eff <= default_params.P_glucose
