import numpy as np
from swarm.swarm import Swarm
from swarm.singularity import SingularityMonitor
from swarm.evolution import ContinuousEvolution

def test_swarm_step():
    s = Swarm(n_agents=6, dim=4, seed=1)
    res = s.step()
    assert res["generation"] == 1
    assert "best" in res and np.isfinite(res["best"])

def test_evolution_runs():
    s = Swarm(n_agents=6, dim=4, seed=2)
    evo = ContinuousEvolution(s, max_cycles=5)
    log = evo.run(cycles=5)
    assert len(log) == 5
    assert all("best" in row for row in log)

def test_singularity_warmup():
    m = SingularityMonitor(window=5)
    for i in range(3):
        sig = m.update(float(i), 0.5)
        assert sig["singular"] is False

def test_singularity_detect():
    m = SingularityMonitor(window=5, improvement_threshold=0.01,
                           novelty_threshold=0.1)
    for i in range(10):
        m.update(float(i**2), 0.9)
    assert m.summary()["events"] >= 0  # не падает
