from death_star.ml.agents import CommanderAgent, ScoutAgent, SniperAgent
from death_star.ml.recommender import Recommender


def test_recommender():
    r = Recommender().recommend()
    assert "strategy" in r


def test_agents():
    ctx = {"n": 4, "q": 1e-3, "strong": True, "g": 5}
    for a in [ScoutAgent(), SniperAgent(), CommanderAgent()]:
        assert isinstance(a.act(ctx), str)
