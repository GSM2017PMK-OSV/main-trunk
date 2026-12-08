from death_star.config import ModelConfig
from death_star.core.model import BlitzkriegModel


def test_run_dj():
    m = BlitzkriegModel(ModelConfig(n=3))
    f = lambda x: 0
    res = m.run(f, eps=0, shots=5, seed=1)
    assert len(res["outcomes"]) == 5


def test_run_shor():
    m = BlitzkriegModel(ModelConfig(n=3))
    f = lambda x: x % 2
    res = m.run(f, eps=1, shots=5, seed=1)
    assert res["eps"] == 1
