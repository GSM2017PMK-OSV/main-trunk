import numpy as np

from samadhi.model import Consciousness
from samadhi.states import SamadhiLevel, classify_state


def test_scattered_is_vyutthana():
    c = Consciousness(n_objects=5, attention=np.ones(5))
    assert classify_state(c) == SamadhiLevel.VYUTTHANA


def test_focused_is_dharana_or_higher():
    c = Consciousness(
        n_objects=5, attention=np.array([0.7, 0.1, 0.1, 0.05, 0.05])
    )
    assert classify_state(c) in (SamadhiLevel.DHARANA, SamadhiLevel.DHYANA)


def test_deep_focus_is_samadhi():
    c = Consciousness(
        n_objects=5,
        attention=np.array([0.99, 0.0025, 0.0025, 0.0025, 0.0025]),
    )
    c.subject_self = 0.05
    assert classify_state(c) in (
        SamadhiLevel.SAVIKALPA,
        SamadhiLevel.NIRVIKALPA,
    )
