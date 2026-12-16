"""Safety game and invariants (Terminator layer)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .model import Swarm


@dataclass
class Invariant:
    """A safety invariant over the swarm state."""

    name: str
    predicate: Callable[[Swarm], bool]

    def holds(self, swarm: Swarm) -> bool:
        return bool(self.predicate(swarm))


def safety_game_check(
    swarm: Swarm,
    invariants: list[Invariant],
    adversary_actions: list[Callable[[Swarm], None]],
) -> tuple[bool, list[str]]:
    """Simple one-step safety check.

    For each adversary action, apply it and verify all invariants hold.
    Returns (safe, violated_invariant_names).
    """
    violations: list[str] = []
    for action in adversary_actions:
        action(swarm)
        for inv in invariants:
            if not inv.holds(swarm):
                violations.append(inv.name)
    return (len(violations) == 0, violations)


# Default invariants
def invariant_nonempty(swarm: Swarm) -> bool:
    return len(swarm.alive_nodes()) > 0


def invariant_quorum(swarm: Swarm) -> bool:
    from .quorum import bft_quorum
    return len(swarm.alive_nodes()) >= bft_quorum(swarm.cfg.n_nodes)


def invariant_throughput(swarm: Swarm, v_min: float = 1.0) -> bool:
    return swarm.total_throughput() >= v_min
