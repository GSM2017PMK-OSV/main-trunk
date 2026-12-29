import json
from odysseus.llm_agent import (
    all_agent_specs,
    build_agent_spec,
    system_prompt,
    validate_response,
)
from odysseus.model9 import OdysseusModel9


def test_126_agent_specs():
    specs = all_agent_specs()
    assert len(specs) == 126


def test_each_spec_has_4_rejected():
    for spec in all_agent_specs():
        assert len(spec.rejected) == 4
        assert len(spec.accepted) == 5
        assert spec.rejected | spec.accepted == set(
            __import__("odysseus.basis9", fromlist=["BASIS9"]).BASIS9
        )


def test_system_prompt_contains_lists():
    spec = all_agent_specs()[0]
    prompt = system_prompt(spec)
    assert "ACCEPTED (5)" in prompt
    assert "REJECTED (4)" in prompt
    assert spec.name in prompt


def test_validate_response_ok():
    spec = all_agent_specs()[0]
    response = json.dumps({
        "agent": spec.name,
        "rejected": spec.rejected_str,
        "answer": "test",
        "prediction": None,
        "confidence": 0.9,
    })
    result = validate_response(response, spec)
    assert result["valid"] is True


def test_validate_response_invalid_json():
    spec = all_agent_specs()[0]
    result = validate_response("not json", spec)
    assert result["valid"] is False


def test_validate_response_wrong_agent():
    spec = all_agent_specs()[0]
    other = all_agent_specs()[1]
    response = json.dumps({
        "agent": other.name,
        "rejected": other.rejected_str,
        "answer": "test",
        "confidence": 0.9,
    })
    result = validate_response(response, spec)
    assert result["valid"] is False
