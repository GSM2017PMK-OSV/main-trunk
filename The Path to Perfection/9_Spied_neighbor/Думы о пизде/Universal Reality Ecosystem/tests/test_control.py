import pytest
from ure.control import ApprovalRequired, PolicyDenied, SafetyPolicy
from ure.models import ActionProposal


def test_allowlisted_low_risk_action():
    policy = SafetyPolicy(allowlist={"read_status"})
    assert policy.authorize(ActionProposal("read_status", 0.05))


def test_unlisted_action_denied():
    policy = SafetyPolicy()
    with pytest.raises(PolicyDenied):
        policy.authorize(ActionProposal("anything", 0.01))


def test_system_change_requires_approval():
    policy = SafetyPolicy(allowlist={"change_config"})
    proposal = ActionProposal("change_config", 0.1, category="system_change")
    with pytest.raises(ApprovalRequired):
        policy.authorize(proposal)
    assert policy.authorize(proposal, human_approved=True)
