import numpy as np
import pytest
from bbb_model.capillary import CapillaryFlow
from bbb_model.parameters import PhysiologicalParameters


@pytest.mark.unit
def test_flow_rate_positive(default_params):
    cf = CapillaryFlow(default_params)
    assert cf.flow_rate() > 0


@pytest.mark.unit
def test_flow_scales_with_r4(default_params):
    cf = CapillaryFlow(default_params)
    Q1 = cf.flow_rate(default_params.R0)
    Q2 = cf.flow_rate(2 * default_params.R0)
    assert Q2 == pytest.approx(16 * Q1, rel=1e-10)


@pytest.mark.unit
def test_velocity_profile_zero_at_wall(default_params):
    cf = CapillaryFlow(default_params)
    R = default_params.R0
    assert cf.velocity_profile(np.array([R]), R)[0] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.unit
def test_velocity_profile_max_at_center(default_params):
    cf = CapillaryFlow(default_params)
    R = default_params.R0
    u_center = cf.velocity_profile(np.array([0.0]), R)[0]
    u_mid = cf.velocity_profile(np.array([R / 2]), R)[0]
    assert u_center > u_mid > 0


@pytest.mark.unit
def test_radius_increases_with_calcium(default_params):
    cf = CapillaryFlow(default_params)
    R_basal = cf.radius_from_calcium(default_params.Ca_basal)
    R_high = cf.radius_from_calcium(2 * default_params.Ca_basal)
    assert R_high > R_basal


@pytest.mark.unit
def test_mean_velocity_consistency(default_params):
    cf = CapillaryFlow(default_params)
    R = default_params.R0
    Q = cf.flow_rate(R)
    assert cf.mean_velocity(R) == pytest.approx(Q / (np.pi * R**2))
