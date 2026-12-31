from river_house.config import default_config, AgentSpec
from river_house.state import State
from river_house.newcomer import NewcomerSpec
from river_house.llm_agent import interpret_newcomer, mock_backend


def _state(cfg):
    names = list(cfg.agents.keys())
    s = State.zeros(names)
    for i, name in enumerate(names):
        s.h[i] = cfg.agents[name].home
    return s


def test_mock_interprets_symbiont():
    cfg = default_config()
    s = _state(cfg)
    cray = NewcomerSpec(
        name="crayfish",
        spec=AgentSpec("crayfish", r=0.2, K=30, gamma=0.4, delta=0.02, lam=0.01,
                       mu=0.1, nu=0.05, chi=0.05, eta=0.8, home=4, discount=0.9),
        alpha_to={}, alpha_from={},
    )
    out = interpret_newcomer(cfg, s, cray, mock_backend())
    assert "prediction" in out and "explanation" in out
    assert isinstance(out["explanation"], str)
