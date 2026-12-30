import numpy as np

from samadhi.metrics import (
    concentration_index,
    stability,
    subject_object_fusion,
)
from samadhi.model import Consciousness


def test_concentration_bounds():
    c = Consciousness(n_objects=4, attention=np.array([1, 0, 0, 0], dtype=float))
    assert 0.0 <= concentration_index(c) <= 1.0
    assert concentration_index(c) > 0.99


def test_fusion_bounds():
    c = Consciousness(n_objects=4)
    c.subject_self = 0.0
    assert subject_object_fusion(c) == 1.0


def test_stability_constant():
    history = [{"concentration": 0.9} for _ in range(30)]
    assert stability(history) > 0.99
