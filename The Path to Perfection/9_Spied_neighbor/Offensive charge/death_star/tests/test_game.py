from death_star.config import ModelConfig
from death_star.core.game import GameModel


def test_decide_returns():
    g = GameModel(ModelConfig(n=8, p_theta=0.9))
    r = g.decide()
    assert r.strategy in {"DJ (блицкриг)", "Shor (осада+QFT)", "смешанная"}


def test_strong_prefers_shor():
    g = GameModel(ModelConfig(n=8, p_theta=0.99))
    assert "Shor" in g.decide().strategy
