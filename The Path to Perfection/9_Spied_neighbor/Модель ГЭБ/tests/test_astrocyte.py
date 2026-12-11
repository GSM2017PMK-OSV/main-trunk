import numpy as np
import pytest
from bbb_model.astrocyte import AstrocyteDynamics


@pytest.mark.unit
def test_starling_flux_sign(default_params):
    ast = AstrocyteDynamics(default_params)
    J = ast.starling_flux(dP=100.0, dPi=10.0)
    assert J > 0  # filtration out of capillary


@pytest.mark.unit
def test_aqp4_flux_linear(default_params):
    ast = AstrocyteDynamics(default_params)
    J1 = ast.aqp4_water_flux(1.0)
    J2 = ast.aqp4_water_flux(2.0)
    assert J2 == pytest.approx(2 * J1)


@pytest.mark.unit
def test_calcium_steady_state(default_params):
    ast = AstrocyteDynamics(default_params)
    Ca = ast.steady_calcium(glutamate=1e-6)
    assert Ca > default_params.Ca_basal


@pytest.mark.unit
def test_calcium_derivative_zero_at_steady(default_params):
    ast = AstrocyteDynamics(default_params)
    g = 1e-6
    Ca_ss = ast.steady_calcium(g)
    dCa = ast.calcium_derivative(Ca_ss, g)
    assert dCa == pytest.approx(0.0, abs=1e-12)


@pytest.mark.unit
def test_calcium_decays_without_input(default_params):
    ast = AstrocyteDynamics(default_params)
    Ca0 = 2 * default_params.Ca_basal
    dCa = ast.calcium_derivative(Ca0, 0.0)
    assert dCa < 0
