import pytest
from army import (ArmyAgent, ArmyContext, cycle, is_legit_authority,
                  is_valid_request, transform)
from army.bridge import Environment, route
from mashka import AbsurdAction, CivilAgent, CivilContext, HorizontalRequest


def _civil():
    return HorizontalRequest(
        agent=CivilAgent(name="Иванов"),
        action=AbsurdAction(name="Машку за ляжку"),
        context=CivilContext(kind="дружеская"),
    )


def test_legit_authority():
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    assert is_legit_authority(s, p)
    assert not is_legit_authority(p, s)


def test_valid_requires_recognition():
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    assert is_valid_request(s, p, recognized=True)
    assert not is_valid_request(s, p, recognized=False)


def test_transform_requires_army_context():
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    ctx = ArmyContext(ustav_active=False)
    with pytest.raises(ValueError):
        transform(c, p, s, ctx)


def test_transform_requires_senior():
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    with pytest.raises(ValueError):
        transform(c, p, p, ArmyContext())


def test_transform_produces_vertical():
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    v = transform(c, p, s, ArmyContext())
    assert "Разрешите нам выполнить" in v.utterance
    assert "товарищ" in v.utterance
    assert v.deontic_only


def test_route_civil():
    c = _civil()
    assert route(c, Environment.CIVIL) == "Можно Машку за ляжку?"


def test_route_army():
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    out = route(c, Environment.ARMY, p, s, ArmyContext())
    assert "Разрешите нам выполнить" in out


def test_cycle_success():
    c = _civil()
    p = ArmyAgent(name="рядовой", rank=1)
    s = ArmyAgent(name="сержант", rank=3)
    r = cycle(c, p, s, ArmyContext(), action_allowed=True, legitimacy=1.0)
    assert r.success
