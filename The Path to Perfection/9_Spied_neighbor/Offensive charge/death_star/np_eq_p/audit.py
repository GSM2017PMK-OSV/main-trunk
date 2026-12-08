"""Аудит P-решений: append-only, hash-chain."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class PolyAuditEntry:
    ts: float
    task: str
    n: int
    completed: bool
    reason: str
    degree: int
    depends_on: str | None
    prev: str
    hash: str = ""


class PolyAudit:
    def __init__(self, path: str = "np_eq_p_audit.jsonl"):
        self.path = Path(path)
        self.last = "GENESIS"
        if self.path.exists():
            lines = self.path.read_text().strip().splitlines()
            if lines:
                self.last = json.loads(lines[-1])["hash"]

    def log(
        self, task: str, n: int, completed: bool, reason: str, degree: int, depends_on: str | None
    ) -> PolyAuditEntry:
        e = PolyAuditEntry(
            ts=time.time(),
            task=task,
            n=n,
            completed=completed,
            reason=reason,
            degree=degree,
            depends_on=depends_on,
            prev=self.last,
        )
        payload = json.dumps(asdict(e), sort_keys=True, ensure_ascii=False)
        e.hash = hashlib.sha256(payload.encode()).hexdigest()
        self.last = e.hash
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
        return e

    def verify(self) -> bool:
        if not self.path.exists():
            return True
        prev = "GENESIS"
        for line in self.path.read_text().strip().splitlines():
            e = json.loads(line)
            if e["prev"] != prev:
                return False
            payload = {k: v for k, v in e.items() if k != "hash"}
            h = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if h != e["hash"]:
                return False
            prev = e["hash"]
        return True
