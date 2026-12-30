import numpy as np
import pytest

from samadhi.model import Consciousness
from samadhi.multipractice import group_meditate
from samadhi.trainer import train


def test_noise_requires_rng():
    c = Consciousness(n_objects=3)
    with pytest.raises(ValueError):
        c.step(focus=0, lr=0.1, noise=0.05, rng=None)


def test_focus_out_of_range():
    c = Consciousness(n_objects=3)
    with pytest.raises(IndexError):
        c.step(focus=5, lr=0.1)


def test_single_object_concentration():
    c = Consciousness(n_objects=1, attention=np.array([1.0]))
    assert c.concentration() == 1.0
    assert c.max_entropy() == 0.0


def test_noise_still_reaches_samadhi():
    _, report = train(steps=600, lr=0.1, noise=0.005, seed=7)
    assert report.reached, (
        f"level={report.final_level}, conc={report.final_concentration}"
    )


def test_group_meditate():
    res = group_meditate(
        n_practitioners=3, steps=300, lr=0.1, noise=0.0, seed=3
    )
    assert res.reached_ratio >= 0.66
    assert res.mean_concentration > 0.85


def test_determinism_same_seed():
    _, r1 = train(steps=150, lr=0.1, noise=0.01, seed=99)
    _, r2 = train(steps=150, lr=0.1, noise=0.01, seed=99)
    assert r1.final_concentration == r2.final_concentrationtests/test_model.py
