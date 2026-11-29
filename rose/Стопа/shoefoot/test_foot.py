import numpy as np
import pytest
from shoefoot import Params, simulate, foot_response


def test_torque_shares_sum_to_ground_torque():
    f = foot_response(simulate(Params()))
    s = f.tau_shoe + f.tau_fascia + f.tau_muscle
    assert np.allclose(s, f.tau_ground, atol=1e-6)


def test_stiffer_shoe_unloads_muscle_and_fascia():
    a = foot_response(simulate(Params(k_theta=20.0)))
    b = foot_response(simulate(Params(k_theta=200.0)))
    assert b.tau_muscle.max() < a.tau_muscle.max()
    assert b.fascia_energy.max() < a.fascia_energy.max()


def test_no_torque_before_cop_passes_mtp():
    r = simulate(Params()); f = foot_response(r)
    early = r.t < 0.3 * r.t[-1]
    assert np.allclose(f.tau_ground[early], 0.0)
