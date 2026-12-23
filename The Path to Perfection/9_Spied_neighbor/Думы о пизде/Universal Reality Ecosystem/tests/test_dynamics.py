import pytest
from ure.dynamics import step_state
from ure.models import SystemState


def test_state_moves_toward_target():
    state = SystemState(memory=0.0)
    target = SystemState(memory=1.0)
    updated = step_state(state, target, learning_rate=0.2)
    assert 0.0 < updated.memory < 1.0


def test_learning_rate_validation():
    with pytest.raises(ValueError):
        step_state(SystemState(), SystemState(), learning_rate=2)
