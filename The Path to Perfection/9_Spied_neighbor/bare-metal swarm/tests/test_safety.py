from swarm.model import Swarm, SwarmConfig
from swarm.safety import (
    Invariant, safety_game_check,
    invariant_nonempty, invariant_quorum,
)


def test_invariant_nonempty_holds():
    s = Swarm.create(SwarmConfig(n_nodes=5))
    inv = Invariant("nonempty", invariant_nonempty)
    assert inv.holds(s)


def test_safety_game_safe():
    s = Swarm.create(SwarmConfig(n_nodes=10))
    invs = [Invariant("nonempty", invariant_nonempty)]
    actions = [lambda sw: None]  # no-op
    safe, violations = safety_game_check(s, invs, actions)
    assert safe
    assert violations == []


def test_safety_game_violation():
    s = Swarm.create(SwarmConfig(n_nodes=10))
    invs = [Invariant("nonempty", invariant_nonempty)]

    def kill_all(sw):
        for n in sw.nodes:
            n.alive = False

    safe, violations = safety_game_check(s, invs, [kill_all])
    assert not safe
    assert "nonempty" in violations
