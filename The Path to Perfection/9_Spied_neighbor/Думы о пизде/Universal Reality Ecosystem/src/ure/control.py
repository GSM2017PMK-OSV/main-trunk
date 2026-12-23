from dataclasses import dataclass, field

from .models import ActionProposal


class PolicyDenied(RuntimeError):
    pass


class ApprovalRequired(RuntimeError):
    pass


@dataclass
class SafetyPolicy:
    allowlist: set[str] = field(default_factory=set)
    max_auto_risk: float = 0.25
    approval_categories: set[str] = field(
        default_factory=lambda: {"external_side_effect", "system_change", "financial", "delete", "permission_change"}
    )
    denied_categories: set[str] = field(
        default_factory=lambda: {"credential_theft", "security_bypass", "destructive_malware"}
    )

    def authorize(self, proposal: ActionProposal, human_approved: bool = False) -> bool:
        if proposal.action not in self.allowlist:
            raise PolicyDenied("Action is not on the tool allowlist")
        if proposal.category in self.denied_categories:
            raise PolicyDenied("Action category is denied")
        requires = (
            proposal.category in self.approval_categories
            or not proposal.reversible
            or proposal.risk > self.max_auto_risk
        )
        if requires and not human_approved:
            raise ApprovalRequired("Explicit human approval is required")
        return True
