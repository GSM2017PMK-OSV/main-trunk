import numpy as np
from src.model import GrapheneModel
from src import invariants
from swarm.swarm import Swarm
from swarm.evolution import ContinuousEvolution
from swarm.safety import SwarmSafety

def test_full_pipeline():
    g = GrapheneModel()
    sigma = g.sigma()
    checks = invariants.validate_all(g.EF, g.T, g.tau, sigma)
    assert all(checks.values()), checks

    s = Swarm(n_agents=6, dim=4, seed=7)
    evo = ContinuousEvolution(s, max_cycles=5)
    log = evo.run(cycles=5)
    assert len(log) == 5

    safety = SwarmSafety()
    audit = safety.audit(s)
    assert audit["finite"]
    assert audit["mutation_rate_ok"]
