import numpy as np
import pytest
from shoefoot import Params, compute_metrics, simulate
from shoefoot.params import series_stiffness


def test_series_stiffness_softer_than_each():
    k = series_stiffness(2e5, 1e4)
    assert k < 1e4 < 2e5
    assert k == pytest.approx(1 / (1 / 2e5 + 1 / 1e4))


def test_contact_ends_and_force_nonnegative():
    r = simulate(Params())
    assert 0.1 < r.contact_time < 0.5
    assert np.all(r.Fg >= 0)


def test_impulse_momentum_theorem():
    p = Params()
    r = simulate(p)
    M = p.body_mass
    vcm0 = -p.v0
    vcm1 = (p.m1 * r.v1[-1] + p.m2 * r.v2[-1]) / M
    t, F = r.t, r.Fg
    J = np.sum(0.5 * (F[1:] + F[:-1]) * np.diff(t)) - M * p.g * t[-1]
    assert J == pytest.approx(M * (vcm1 - vcm0), rel=0.02)


def test_energy_conserved_without_damping():
    p = Params(zeta_s=0.0, c_t=0.0, beta=0.0)
    r = simulate(p)

    def E(i):
        ds = max(-r.y1[i], 0)
        dL = r.y1[i] - r.y2[i]
        U = 0.5 * p.k_s * ds**2 + 0.25 * p.k_s3 * ds**4 + 0.5 * (p.k_t + p.kappa * p.a0) * dL**2
        K = 0.5 * p.m1 * r.v1[i] ** 2 + 0.5 * p.m2 * r.v2[i] ** 2
        G = p.m1 * p.g * r.y1[i] + p.m2 * p.g * r.y2[i]
        return U + K + G

    e0, e1 = E(0), E(len(r.t) - 1)
    assert e1 == pytest.approx(e0, rel=0.03)


def test_loading_rate_grows_with_shoe_stiffness_when_tuning_off():
    lr = [compute_metrics(simulate(Params(k_s=k, beta=0.0)))["loading_rate_N_s"] for k in (1e5, 2e5, 4e5)]
    assert lr[0] < lr[1] < lr[2]


def test_damping_reduces_return_fraction():
    lo = compute_metrics(simulate(Params(zeta_s=0.05)))["shoe_return_fraction"]
    hi = compute_metrics(simulate(Params(zeta_s=0.40)))["shoe_return_fraction"]
    assert hi < lo <= 1.0


def test_muscle_tuning_lowers_leg_stiffness_in_firm_shoe():
    on = compute_metrics(simulate(Params(k_s=4e5, beta=0.3)))["leg_stiffness_N_m"]
    off = compute_metrics(simulate(Params(k_s=4e5, beta=0.0)))["leg_stiffness_N_m"]
    assert on < off


def test_validation():
    with pytest.raises(ValueError):
        Params(k_s=-1).validate()
    with pytest.raises(ValueError):
        Params(foot_mass_frac=0.9).validate()
