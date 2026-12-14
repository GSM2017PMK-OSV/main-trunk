import numpy as np
from smam import information


def test_shannon_uniform():
    p = np.ones(4) / 4
    assert abs(information.shannon_entropy(p) - 2.0) < 1e-12


def test_shannon_zero():
    p = np.array([1.0, 0.0])
    assert abs(information.shannon_entropy(p)) < 1e-12


def test_mutual_information_independent():
    joint = np.outer([0.5, 0.5], [0.5, 0.5])
    assert abs(information.mutual_information(joint)) < 1e-12


def test_landauer():
    E = information.landauer_cost(1.0, 300.0)
    assert E > 0


def test_entropy_growth():
    dS = information.entropy_growth(1.0, 10.0)
    assert dS > 0
