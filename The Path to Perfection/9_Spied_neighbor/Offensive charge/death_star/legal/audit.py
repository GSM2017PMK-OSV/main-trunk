"""Аудит: кто, когда, как использовал модель."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AuditEntry:
    timestamp: float
    actor: str
    action: str
    resource: str
    license_id: str
    allowed: bool
    detail: str = ""
    prev_hash: str = ""
    hash: str = ""


class AuditLog:
    """Неизменяемый (append-only) журнал с цепочкой хешей."""

    def __init__(self, path: str = "legal_audit.jsonl"):
        self.path = Path(path)
        self.last_hash = "GENESIS"
        if self.path.exists():
            lines = self.path.read_text().strip().splitlines()
            if lines:
                self.last_hash = json.loads(lines[-1])["hash"]

    def log(
        self, actor: str, action: str, resource: str, license_id: str, allowed: bool, detail: str = ""
    ) -> AuditEntry:
        e = AuditEntry(
            timestamp=time.time(),
            actor=actor,
            action=action,
            resource=resource,
            license_id=license_id,
            allowed=allowed,
            detail=detail,
            prev_hash=self.last_hash,
        )
        payload = json.dumps(asdict(e), sort_keys=True, ensure_ascii=False)
        e.hash = hashlib.sha256(payload.encode()).hexdigest()
        self.last_hash = e.hash
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        return e

    def verify_chain(self) -> bool:
        if not self.path.exists():
            return True
        prev = "GENESIS"
        for line in self.path.read_text().strip().splitlines():
            e = json.loads(line)
            if e["prev_hash"] != prev:
                return False
            payload = {k: v for k, v in e.items() if k != "hash"}
            h = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if h != e["hash"]:
                return False
            prev = e["hash"]
        return True
