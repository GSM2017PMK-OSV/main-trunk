import numpy as np

from src.core.printttttttciples import SevenPrintttttttciples


def test_q1_normalized():
    psi = np.array([1.0, 1.0, 0.0, 0.0])
    q = np.array([10, 4, 2, 1])
    val = SevenPrintttttttciples.q1_mentalism(psi, q)
    assert 0 <= val <= 10


def test_q2_perfect():
    lambdas = {"a": 2.0, "b": 3.0}
    targets = {"a": 2.0, "b": 3.0}
    assert SevenPrintttttttciples.q2_correspondence(lambdas, targets) == 1.0


def test_q7_balance():
    assert SevenPrintttttttciples.q7_gender(40, 40) == 1.0
    assert SevenPrintttttttciples.q7_gender(40, 0) == 0.0
