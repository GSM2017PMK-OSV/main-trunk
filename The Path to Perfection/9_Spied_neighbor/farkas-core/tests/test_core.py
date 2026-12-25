import numpy as np
from farkas.core import farkas_certificate


def test_feasible_simple():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    res = farkas_certificate(A, b)
    assert res.kind == "feasible"
    assert res.x is not None
    assert np.all(A @ res.x <= b + 1e-7)


def test_infeasible_simple():
    # x <= -1 и -x <= -1  => x <= -1 и x >= 1 — несовместно
    A = np.array([[1.0], [-1.0]])
    b = np.array([-1.0, -1.0])
    res = farkas_certificate(A, b)
    assert res.kind == "infeasible"
    assert res.y is not None
    assert np.all(res.y >= -1e-9)
    assert abs(A.T @ res.y).max() < 1e-6
    assert b @ res.y < -1e-9


def test_infeasible_two_vars():
    # x + y <= 1, -x - y <= -2  =>  x+y <=1 и x+y >=2
    A = np.array([[1.0, 1.0], [-1.0, -1.0]])
    b = np.array([1.0, -2.0])
    res = farkas_certificate(A, b)
    assert res.kind == "infeasible"
    assert b @ res.y < -1e-9
