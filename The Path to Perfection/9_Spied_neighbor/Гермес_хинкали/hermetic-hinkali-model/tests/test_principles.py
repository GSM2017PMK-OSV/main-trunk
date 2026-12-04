import numpy as np

from src.core.principles import SevenPrinciples


def test_q1_normalized():
    psi = np.array([1.0, 1.0, 0.0, 0.0])
    q = np.array([10, 4, 2, 1])
    val = SevenPrinciples.q1_mentalism(psi, q)
    assert 0 <= val <= 10


def test_q2_perfect():
    lambdas = {"a": 2.0, "b": 3.0}
    targets = {"a": 2.0, "b": 3.0}
    assert SevenPrinciples.q2_correspondence(lambdas, targets) == 1.0


def test_q7_balance():
    assert SevenPrinciples.q7_gender(40, 40) == 1.0
    assert SevenPrinciples.q7_gender(40, 0) == 0.0
