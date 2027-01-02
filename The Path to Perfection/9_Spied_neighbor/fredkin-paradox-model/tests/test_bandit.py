import numpy as np

from fredkin.bandit import Bandit


def test_bandit_picks_best():
    u = np.array([10.0, 9.0, 8.0])
    res = Bandit(u, sigma=0.5, tau=0.1, budget=2.0).run(
        rng=np.random.default_rng(42)
    )
    assert res.best_arm == 0
    assert res.n_pulls > 0
    assert res.total_cost > 0
