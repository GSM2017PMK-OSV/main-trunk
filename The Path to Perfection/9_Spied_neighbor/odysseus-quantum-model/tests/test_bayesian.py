import numpy as np
from odysseus.bayesian import all_agents, make_committed_agent
from odysseus.interpretations import COPENHAGEN


def test_seven_agents():
    agents = all_agents()
    assert len(agents) == 7


def test_priors_sum_to_one():
    for a in all_agents():
        assert np.isclose(a.prior.sum(), 1.0)


def test_committed_agent_is_delta():
    a = make_committed_agent("copenhagen", COPENHAGEN)
    assert np.isclose(a.prior.sum(), 1.0)
    assert (a.prior == 0).sum() == 6


def test_posterior_normalizes():
    a = all_agents()[0]
    likelihood = np.array([0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2])
    post = a.posterior(likelihood)
    assert np.isclose(post.sum(), 1.0)
