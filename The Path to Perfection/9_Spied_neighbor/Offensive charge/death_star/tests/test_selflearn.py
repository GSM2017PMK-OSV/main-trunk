import torch
from death_star.config import ModelConfig
from death_star.ml.neural import StrategyNet
from death_star.selflearn.curriculum import Curriculum
from death_star.selflearn.distill import Distiller
from death_star.selflearn.evolve import Evolver
from death_star.selflearn.guard import ForgetGuard
from death_star.selflearn.loop import SelfLearnLoop
from death_star.selflearn.memory import Experience, ExperienceMemory
from death_star.selflearn.selfplay import SelfPlay


def test_memory():
    m = ExperienceMemory(capacity=10)
    for i in range(5):
        m.add(Experience([1, 0.1, 1, 0.5, 100, 50], 0, 1.0, 0, 0, float(i)))
    assert len(m) == 5
    assert m.stats()["size"] == 5
    assert len(m.hard_examples(2)) == 2


def test_selfplay():
    sp = SelfPlay()
    cfgs = sp.generate(8)
    assert len(cfgs) == 8
    a, u = sp.label(cfgs[0])
    assert a in (0, 1, 2)


def test_distill_step():
    d = Distiller()
    x = torch.randn(4, 6)
    y = torch.tensor([0, 1, 0, 1])
    loss = d.step(x, y)
    assert isinstance(loss, float)


def test_evolver():
    e = Evolver(ModelConfig(n=4))
    r = e.step()
    assert "score" in r


def test_curriculum():
    c = Curriculum(start=2)
    for _ in range(10):
        c.update(0.9)
    assert c.n >= 2


def test_guard():
    net = StrategyNet()
    x = torch.randn(8, 6)
    y = torch.tensor([0] * 8)
    g = ForgetGuard(net, x, y)
    assert 0.0 <= g.accuracy(net) <= 1.0
    assert float(g.penalty(net)) >= 0.0


def test_loop_runs():
    loop = SelfLearnLoop(epochs=3, batch=4)
    hist = loop.run()
    assert len(hist) == 3
    assert "final_acc" in loop.summary()
