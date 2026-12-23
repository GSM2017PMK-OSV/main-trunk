from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

ROLES = {"FATHER", "MOTHER", "SON", "DAUGHTER", "SYSTEM"}
MESSAGE_TYPES = {
    "GOAL",
    "OBSERVATION",
    "TASK_PROPOSAL",
    "APPROVAL_REQUEST",
    "APPROVAL_GRANTED",
    "EXECUTE",
    "RESULT",
    "TELEMETRY",
    "AUDIT_EVENT",
    "ERROR",
    "STOP",
}


@dataclass
class Message:
    sender: str
    recipient: str
    message_type: str
    payload: dict[str, Any]
    risk: float = 0.0
    requires_human_approval: bool = False
    schema_version: str = "1.0"
    message_id: str = ""
    correlation_id: str = ""

    def __post_init__(self):
        if self.sender not in ROLES or self.recipient not in ROLES:
            raise ValueError("unknown role")
        if self.message_type not in MESSAGE_TYPES:
            raise ValueError("unknown message type")
        if not 0 <= self.risk <= 1:
            raise ValueError("risk must be in [0,1]")
        if not self.message_id:
            self.message_id = str(uuid4())
        if not self.correlation_id:
            self.correlation_id = self.message_id

    def to_dict(self) -> dict:
        return {"timestamp": datetime.now(timezone.utc).isoformat(), **asdict(self)}
