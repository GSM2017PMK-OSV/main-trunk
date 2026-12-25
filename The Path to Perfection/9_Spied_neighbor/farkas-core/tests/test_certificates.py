import numpy as np
from farkas.core import farkas_certificate
from farkas.certificates import verify_certificate


def test_verify_feasible():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    res = farkas_certificate(A, b)
    chk = verify_certificate(A, b, res)
    assert chk["ok"]


def test_verify_infeasible():
    A = np.array([[1.0], [-1.0]])
    b = np.array([-1.0, -1.0])
    res = farkas_certificate(A, b)
    chk = verify_certificate(A, b, res)
    assert chk["ok"]
    assert chk["details"]["b^T_y_negative"]
