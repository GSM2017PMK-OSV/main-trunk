from death_star.config import ModelConfig
from death_star.core.game import GameModel
from death_star.core.model import BlitzkriegModel
from death_star.ml.recommender import Recommender


def test_full_pipeline():
    cfg = ModelConfig(n=6, q=1e-4, p_theta=0.8)
    m = BlitzkriegModel(cfg)
    res = m.run(lambda x: x % 2, eps=1, shots=3, seed=0)
    assert len(res["outcomes"]) == 3
    r = Recommender(cfg).recommend()
    assert r["T"] >= 1
    g = GameModel(cfg).decide()
    assert g.utility is not None
