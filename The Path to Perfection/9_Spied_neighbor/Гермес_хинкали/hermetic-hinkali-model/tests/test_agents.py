import numpy as np

from src.agents.daughter_ldo import DaughterLDO
from src.agents.son_agent import SonAgent


def test_son_learns():
    son = SonAgent()
    x = np.ones(8)
    err_before = son.train_episode(x, 1.0)
    for _ in range(50):
        err_after = son.train_episode(x, 1.0)
    assert err_after <= err_before


def test_daughter_eats():
    ldo = DaughterLDO()
    before = ldo.status()
    ldo.eat({"cpu": 0.5, "ram": 0.5, "disk": 0.5})
    after = ldo.status()
    assert after["growth"] > before["growth"]
