import numpy as np
from cucumber_model.model import CucumberModel, ModelParams
from cucumber_model.feedback import simulate_reality


def test_feedback_noisy_shares_sum_to_one():
    sol = CucumberModel(ModelParams(n_agents=3)).solve()
    fb = simulate_reality(sol, rng=np.random.default_rng(0))
    assert abs(sum(fb.observed_shares) - 1.0) < 1e-6


def test_feedback_contamination_non_negative():
    sol = CucumberModel(ModelParams()).solve()
    fb = simulate_reality(sol, rng=np.random.default_rng(1))
    assert fb.observed_contamination >= 0
