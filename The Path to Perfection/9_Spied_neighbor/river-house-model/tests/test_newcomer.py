from river_house.config import default_config, AgentSpec
from river_house.state import State
from river_house.newcomer import NewcomerSpec, predict_newcomer


def _state(cfg):
    names = list(cfg.agents.keys())
    s = State.zeros(names)
    for i, name in enumerate(names):
        s.h[i] = cfg.agents[name].home
    return s


def test_crayfish_is_symbiont():
    cfg = default_config()
    s = _state(cfg)
    cray = NewcomerSpec(
        name="crayfish",
        spec=AgentSpec("crayfish", r=0.2, K=30, gamma=0.4, delta=0.02, lam=0.01,
                       mu=0.1, nu=0.05, chi=0.05, eta=0.8, home=4, discount=0.9),
        alpha_to={}, alpha_from={},
    )
    pred = predict_newcomer(cfg, s, cray)
    assert pred["role"] in ("симбионт", "жертва/едок мусора")


def test_big_predator_is_contender():
    cfg = default_config()
    s = _state(cfg)
    big = NewcomerSpec(
        name="big_predator",
        spec=AgentSpec("big_predator", r=0.1, K=20, gamma=0.8, delta=0.02, lam=0.01,
                       mu=0.3, nu=0.05, chi=0.1, eta=1.2, home=1, discount=0.3),
        alpha_to={"okun": 0.05, "ukleika": 0.03},
        alpha_from={"som": 0.01},
    )
    pred = predict_newcomer(cfg, s, big)
    assert pred["niche_index"] > 0
    assert pred["likely_strategy"] == "D"
