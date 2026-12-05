"""Привилегия: адвокатская тайна и защищённые коммуникации."""
from dataclasses import dataclass, field
from enum import Enum

class PrivilegeType(str, Enum):
    ATTORNEY_CLIENT = "адвокат-клиент"
    DOCTOR_PATIENT = "врач-пациент"
    CLERGY = "священник"
    TRADE_SECRET = "коммерческая тайна"
    NDA = "NDA"
    SELF = "самообвинение (nemo tenetur)"

@dataclass
class Privilege:
    """Привилегированные коммуникации не подлежат раскрытию."""
    types: list = field(default_factory=lambda: [PrivilegeType.ATTORNEY_CLIENT,
                                                 PrivilegeType.SELF])
    protected: set = field(default_factory=set)

    def protect(self, message_id: str, ptype: PrivilegeType) -> None:
        self.protected.add(f"{ptype.value}:{message_id}")

    def is_protected(self, message_id: str) -> bool:
        return any(k.endswith(f":{message_id}") for k in self.protected)

    def can_disclose(self, message_id: str, requester: str,
                     consent: bool = False) -> bool:
        if not self.is_protected(message_id):
            return True
        # привилегия снимается ТОЛЬКО согласием субъекта
        return consent

    def refuse_disclosure(self, message_id: str, requester: str) -> dict:
        return {
            "blocked": True,
            "reason": "привилегия: раскрытие запрещено",
            "message_id": message_id,
            "requester": requester,
        }
