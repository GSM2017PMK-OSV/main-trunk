import numpy as np
import pytest
from cucumber_model.model import CucumberModel, ModelParams
from cucumber_model.optimizer import optimize


def test_optimal_shares_sum_to_one():
    res = optimize(3, c0=10, c_dop=1, k_deg=0.5)
    assert res.shares.sum() == pytest.approx(1.0)
    assert np.allclose(res.shares, 1 / 3)


def test_contamination_below_threshold():
    res = optimize(2, c0=10, c_dop=1, k_deg=0.5)
    assert res.contamination_after <= 1.0 + 1e-6


def test_full_model_solves():
    model = CucumberModel(ModelParams(n_agents=2))
    sol = model.solve()
    assert sol.mass_remaining >= 0
    assert sol.energy_total > 0
    assert sol.entropy_total >= 0
    assert sol.sheep_safe is True


def test_entropy_grows_with_dissipation():
    m1 = CucumberModel(ModelParams(eta=0.5)).solve()
    m2 = CucumberModel(ModelParams(eta=0.9)).solve()
    assert m1.entropy_total > m2.entropy_total
