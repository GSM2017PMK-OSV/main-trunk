"""LLM-ready agent for the '5 of 9' model.

Generates system prompts and validates responses without calling any LLM API.
"""

from dataclasses import dataclass
from typing import Optional, Protocol
import json

from .basis9 import Axiom9, BASIS9, AXIOM9_DESCRIPTIONS, rank9
from .model9 import OdysseusModel9, Model9Result


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass
class AgentSpec:
    name: str
    rejected: frozenset[Axiom9]
    accepted: frozenset[Axiom9]

    @property
    def rejected_str(self) -> str:
        return ", ".join(sorted(a.value for a in self.rejected))

    @property
    def accepted_str(self) -> str:
        return ", ".join(sorted(a.value for a in self.accepted))


def system_prompt(spec: AgentSpec) -> str:
    accepted_desc = "\n".join(
        f"  - {a.value}: {AXIOM9_DESCRIPTIONS[a][0]} — {AXIOM9_DESCRIPTIONS[a][1]}"
        for a in sorted(spec.accepted, key=rank9)
    )
    rejected_desc = "\n".join(
        f"  - {a.value}: {AXIOM9_DESCRIPTIONS[a][0]} — {AXIOM9_DESCRIPTIONS[a][1]}"
        for a in sorted(spec.rejected, key=rank9)
    )
    return f"""You are an interpreter agent of the Odysseus '5 of 9' model.

IDENTITY: {spec.name}
ACCEPTED ({len(spec.accepted)}):
{accepted_desc}
REJECTED ({len(spec.rejected)}):
{rejected_desc}

RULES:
1. You accept exactly 5 axioms and reject exactly 4.
2. Your predictions MUST match the Born rule.
3. Never reject more or fewer than 4.
4. If another agent disagrees, discuss ontology, not predictions.
5. If you cannot answer, return {{"status": "escalate"}}.

RESPONSE FORMAT (JSON):
{{"agent": "{spec.name}", "rejected": "{spec.rejected_str}", "answer": "...", "prediction": null, "confidence": 0.9}}
"""


def build_agent_spec(result: Model9Result) -> AgentSpec:
    name = "Agent[" + ",".join(
        sorted(a.value for a in result.rejected)
    ) + "]"
    return AgentSpec(
        name=name,
        rejected=result.rejected,
        accepted=result.accepted,
    )


def all_agent_specs() -> list[AgentSpec]:
    m = OdysseusModel9()
    return [build_agent_spec(r) for r in m.all_interpretations()]


def validate_response(response_json: str, spec: AgentSpec) -> dict:
    """Validate agent response against spec."""
    try:
        data = json.loads(response_json)
    except json.JSONDecodeError as e:
        return {"valid": False, "error": f"invalid JSON: {e}"}

    required = {"agent", "rejected", "answer", "confidence"}
    if not required.issubset(data.keys()):
        return {
            "valid": False,
            "error": f"missing keys: {required - set(data.keys())}",
        }

    if data["agent"] != spec.name:
        return {"valid": False, "error": "agent name mismatch"}

    rejected_in_response = {
        s.strip() for s in data["rejected"].split(",") if s.strip()
    }
    if rejected_in_response != {a.value for a in spec.rejected}:
        return {"valid": False, "error": "rejected set mismatch"}

    return {"valid": True, "data": data}


def run_agent(spec: AgentSpec, client: LLMClient, question: str) -> dict:
    """Run one agent against an LLM client."""
    sys = system_prompt(spec)
    raw = client.complete(sys, question)
    return validate_response(raw, spec)


def run_all_agents(client: LLMClient, question: str) -> list[dict]:
    """Run all 126 agents on the same question."""
    return [
        {"spec": spec.name, **run_agent(spec, client, question)}
        for spec in all_agent_specs()
    ]
