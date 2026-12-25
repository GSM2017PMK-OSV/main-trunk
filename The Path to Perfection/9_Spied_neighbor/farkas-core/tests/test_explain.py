import numpy as np
from farkas.explain import extract_and_explain


def test_explain_feasible():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    out = extract_and_explain(A, b)
    assert out["kind"] == "feasible"
    assert "совместна" in out["human"]
    assert out["check"]["ok"]


def test_explain_infeasible():
    A = np.array([[1.0], [-1.0]])
    b = np.array([-1.0, -1.0])
    out = extract_and_explain(A, b)
    assert out["kind"] == "infeasible"
    assert "несовместна" in out["human"]
    assert out["check"]["ok"]
    assert "b^T y" in out["human"]
