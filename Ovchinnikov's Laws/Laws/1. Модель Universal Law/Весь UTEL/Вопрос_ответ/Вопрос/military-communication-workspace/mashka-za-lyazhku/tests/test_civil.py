import pytest
from mashka import AbsurdAction, CivilAgent, CivilContext, HorizontalRequest
from mashka.absurd import abduce, is_absurd
from mashka.context import is_appropriate


def test_abduce_creates_absurd():
    a = abduce("взять предмет")
    assert a.name == "Машку за ляжку"
    assert is_absurd(a)


def test_appropriate_in_friends():
    ctx = CivilContext(kind="дружеская")
    assert is_appropriate(ctx)


def test_horizontal_request_utterance():
    p = CivilAgent(name="Вася")
    a = AbsurdAction(name="Машку за ляжку")
    ctx = CivilContext(kind="дружеская")
    r = HorizontalRequest(agent=p, action=a, context=ctx)
    assert r.utterance == "Можно Машку за ляжку?"
    assert r.is_appropriate
    assert "∨" in r.modality


def test_army_context_not_defined_here():
    """Армейский контекст — за пределами этого репозитория."""
    with pytest.raises(ValueError):
        CivilContext(kind="армейский")
