from cucumber_model.social import SocialAgent
from cucumber_model.memory import Episode
from cucumber_model.learner import adapt_agents


def _ep(safe=True, c=0.5):
    return Episode(0, {}, [0.5, 0.5], 1.0, c, 0.1, safe, reward=0.0)


def test_delta_increases_when_unsafe():
    a = [SocialAgent("sheep", delta=1.0)]
    new = adapt_agents(a, [_ep(safe=False)])
    assert new[0].delta > a[0].delta


def test_gamma_increases_when_dirty():
    a = [SocialAgent("wolf", gamma=1.0)]
    new = adapt_agents(a, [_ep(c=5.0)])
    assert new[0].gamma > a[0].gamma


def test_weights_never_negative():
    a = [SocialAgent("x", gamma=0.01, delta=0.01)]
    new = adapt_agents(a, [_ep(safe=True, c=0.0)], lr=1.0)
    assert new[0].gamma >= 0.01 and new[0].delta >= 0.01
