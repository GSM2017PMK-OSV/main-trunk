from farkas.schema import validate_response, FARKAS_RESPONSE_SCHEMA
from farkas.explain import extract_and_explain
import numpy as np


def test_schema_valid_feasible():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    out = extract_and_explain(A, b)
    payload = {
        "kind": out["kind"],
        "certificate": out["certificate"].tolist() if out["certificate"] is not None else None,
        "check": out["check"],
        "explanation": out["human"],
        "attention": out["attention"],
    }
    ok, errs = validate_response(payload)
    assert ok, errs


def test_schema_rejects_missing():
    ok, errs = validate_response({"kind": "feasible"})
    assert not ok
    assert any("certificate" in e for e in errs)


def test_schema_rejects_degenerate_with_cert():
    payload = {
        "kind": "degenerate",
        "certificate": [1.0, 2.0],
        "check": {"ok": True},
        "explanation": "x",
    }
    ok, errs = validate_response(payload)
    assert not ok
