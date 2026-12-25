import numpy as np
from farkas.core import farkas_certificate
from farkas.attention import attention_report, attention_from_payload


def test_attention_feasible_high_confidence():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    res = farkas_certificate(A, b)
    att = attention_report(A, b, res)
    assert att.confidence > 0.8
    assert att.recommended_action == "accept"
    assert not att.warnings


def test_attention_infeasible_high_confidence():
    A = np.array([[1.0], [-1.0]])
    b = np.array([-1.0, -1.0])
    res = farkas_certificate(A, b)
    att = attention_report(A, b, res)
    assert att.confidence > 0.8
    assert att.recommended_action == "accept"


def test_attention_detects_tampered_payload():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    payload = {
        "kind": "feasible",
        "certificate": [0.0, 0.0],
        "check": {"ok": True},
        "explanation": "fake",
        "attention": {"confidence": 0.99},
    }
    att = attention_from_payload(payload, A, b)
    # агент заявил 0.99, а пересчёт может дать другое
    assert any("confidence" in w for w in att.warnings) or att.confidence < 0.99
