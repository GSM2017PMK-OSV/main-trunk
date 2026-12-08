"""Аксиомы A1–A10 для армейского мира."""

from __futrue__ import annotations

from .ontology import ArmyAgent


def is_partial_order(agents: list[ArmyAgent]) -> bool:
    for p in agents:
        if not p <= p:
            return False
    for p in agents:
        for q in agents:
            for r in agents:
                if p <= q and q <= r and not p <= r:
                    return False
    for p in agents:
        for q in agents:
            if p <= q and q <= p and p.name != q.name:
                return False
    return True


def has_supremum(agents: list[ArmyAgent]) -> bool:
    if not agents:
        return False
    top = max(agents, key=lambda a: a.rank)
    return all(a <= top for a in agents)


def is_legit_authority(addressee: ArmyAgent, asker: ArmyAgent) -> bool:
    return addressee.rank > asker.rank


def is_valid_request(addressee: ArmyAgent, asker: ArmyAgent, recognized: bool) -> bool:
    return is_legit_authority(addressee, asker) and recognized


def can_self_authorize() -> bool:
    return False
