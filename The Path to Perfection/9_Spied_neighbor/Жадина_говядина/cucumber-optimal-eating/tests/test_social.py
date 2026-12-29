import numpy as np
from cucumber_model.social import SocialAgent, fair_share, check_sheep_safe, utility


def test_fair_share_sums_to_one():
    s = fair_share(4)
    assert s.sum() == 1.0
    assert np.allclose(s, 0.25)


def test_sheep_safe_true_when_fair():
    agents = [SocialAgent("wolf", u_min=0.0), SocialAgent("sheep", u_min=0.0)]
    shares = fair_share(2)
    K = np.zeros((2, 2))
    assert check_sheep_safe(agents, shares, contamination=0.5, K=K)


def test_sheep_unsafe_when_wolf_greedy():
    agents = [SocialAgent("wolf", u_min=0.0), SocialAgent("sheep", u_min=0.4)]
    shares = np.array([0.99, 0.01])
    K = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert not check_sheep_safe(agents, shares, contamination=0.5, K=K)


def test_utility_monotone_in_share():
    a = SocialAgent("x")
    u1 = utility(a, 0.2, 0.1, np.array([0.8]), np.array([0.0]))
    u2 = utility(a, 0.8, 0.1, np.array([0.2]), np.array([0.0]))
    assert u2 > u1
