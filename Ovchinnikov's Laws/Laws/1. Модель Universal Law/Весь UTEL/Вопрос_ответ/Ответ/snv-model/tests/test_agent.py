import json

from snv.agent import SNVTool


def test_assess_keys():
    r = SNVTool().assess("龘", 48, 3, 1, 0.0, 0.6)
    assert {"D", "intervals_days", "T_need_days", "feasible"} <= set(r)


def test_function_call_roundtrip():
    t = SNVTool()
    out = json.loads(t.call("snv_assess", json.dumps({"char": "龖", "S": 32, "K": 2, "U": 1})))
    assert out["char"] == "龖"


def test_refit_refuses_with_few_records():
    assert SNVTool().refit()["updated"] is False
