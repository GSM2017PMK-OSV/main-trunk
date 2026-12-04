import numpy as np

from src.core.karma import KarmaEngine


def test_convergence():
    k = KarmaEngine(eta=0.1, n_lives=200)
    theta0 = np.array([1.0, 1.0])
    target = np.array([0.0, 0.0])
    theta, hist = k.train(theta0, target)
    assert hist[-1]["loss"] < hist[0]["loss"]
    assert np.linalg.norm(theta) < 0.1


def test_value_function():
    k = KarmaEngine(gamma=0.5)
    assert k.value_function([1, 1, 1]) == 1 + 0.5 + 0.25
