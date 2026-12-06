"""Тесты элемента «Эфир»: переход порождает желание повторения."""

import pytest
from mashka import CivilAgent, AbsurdAction, CivilContext, HorizontalRequest
from army import ArmyAgent, ArmyContext
from army.aether import (
    Aether, AetherState, AetherParams, AetherEngine,
    simulate_nymphomania, craving_curve,
)
from army.aether_bridge import pleasure_loop


def _civil():
    return HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )


def _agents():
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    return p, s


def test_aether_starts_dormant():
    a = Aether()
    assert a.state == AetherState.DORMANT
    assert a.excitation == 0.0
    assert a.craving == 0.0
    assert not a.wants_more


def test_transform_arouses_aether():
    c = _civil()
    p, s = _agents()
    engine = AetherEngine()
    req, aether = engine.transform_with_pleasure(c, p, s, ArmyContext())
    assert "Разрешите нам выполнить" in req.utterance
    assert aether.cycles_completed == 1
    assert aether.excitation > 0.0


def test_after_cycle_craving_grows():
    c = _civil()
    p, s = _agents()
    engine = AetherEngine()
    _, a1 = engine.transform_with_pleasure(c, p, s, ArmyContext())
    _, a2 = engine.transform_with_pleasure(c, p, s, ArmyContext())
    assert a2.craving > a1.craving


def test_nymphomania_wants_more():
    c = _civil()
    p, s = _agents()
    engine = AetherEngine()
    for _ in range(5):
        engine.transform_with_pleasure(c, p, s, ArmyContext())
    assert engine.wants_more()


def test_craving_curve_grows_to_one():
    curve = craving_curve(n=20)
    assert curve[-1] > curve[0]
    assert curve[-1] <= 1.0


def test_pleasure_loop_returns_utterances():
    c = _civil()
    p, s = _agents()
    engine = AetherEngine()
    utterances = pleasure_loop(c, engine, p, s, ArmyContext(), max_cycles=5)
    assert len(utterances) >= 1
    assert all("Разрешите" in u for u in utterances)


def test_simulate_nymphomania_trajectory():
    traj = simulate_nymphomania(n_cycles=10)
    assert len(traj) == 11
    assert traj[-1].cycles_completed >= 1


def test_aether_symbol_and_number():
    a = Aether()
    assert a.symbol == "Ae"
    assert a.atomic_number == 0
