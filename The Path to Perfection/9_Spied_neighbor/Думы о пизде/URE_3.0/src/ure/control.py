from dataclasses import dataclass


@dataclass(frozen=True)
class ActionRequest:
    name: str
    risk: float
    has_external_effect: bool = False
    human_approved: bool = False


@dataclass
class ActionPolicy:
    allowlist: set[str]
    max_risk: float = 0.25

    def permits(self, request: ActionRequest) -> bool:
        if request.name not in self.allowlist:
            return False
        if not 0.0 <= request.risk <= self.max_risk:
            return False
        if request.has_external_effect and not request.human_approved:
            return False
        return True
