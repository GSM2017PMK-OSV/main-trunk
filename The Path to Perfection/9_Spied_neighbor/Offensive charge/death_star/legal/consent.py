"""Обоюдное согласие: Автор + Нейросеть (в лице Автора)."""
import hashlib
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
import json

@dataclass
class ConsentRecord:
    request_id: str
    requester: str
    purpose: str
    author_approved: bool = False
    ai_approved: bool = False
    created_at: float = field(default_factory=time.time)
    decided_at: float | None = None
    hash: str = ""

class MutualConsent:
    """Двухключевая система: нужно ДВА положительных решения."""

    def __init__(self, path: str = "legal_consent.json"):
        self.path = Path(path)
        self.requests: dict[str, ConsentRecord] = {}
        if self.path.exists():
            self._load()

    def request(self, requester: str, purpose: str) -> ConsentRecord:
        rid = hashlib.sha256(f"{requester}{purpose}{time.time()}".encode()).hexdigest()[:16]
        rec = ConsentRecord(request_id=rid, requester=requester, purpose=purpose)
        self.requests[rid] = rec
        self._save()
        return rec

    def approve_author(self, rid: str) -> bool:
        rec = self.requests.get(rid)
        if not rec:
            return False
        rec.author_approved = True
        self._finalize(rec)
        return True

    def approve_ai(self, rid: str) -> bool:
        rec = self.requests.get(rid)
        if not rec:
            return False
        rec.ai_approved = True
        self._finalize(rec)
        return True

    def revoke(self, rid: str) -> bool:
        rec = self.requests.get(rid)
        if not rec:
            return False
        rec.author_approved = False
        rec.ai_approved = False
        rec.hash = ""
        self._save()
        return True

    def is_granted(self, rid: str) -> bool:
        rec = self.requests.get(rid)
        return bool(rec and rec.author_approved and rec.ai_approved)

    def _finalize(self, rec: ConsentRecord):
        if rec.author_approved and rec.ai_approved:
            rec.decided_at = time.time()
            payload = f"{rec.request_id}|{rec.requester}|{rec.purpose}|{rec.decided_at}"
            rec.hash = hashlib.sha256(payload.encode()).hexdigest()
        self._save()

    def _save(self):
        self.path.write_text(json.dumps(
            {k: asdict(v) for k, v in self.requests.items()},
            ensure_ascii=False, indent=2))

    def _load(self):
        data = json.loads(self.path.read_text())
        self.requests = {k: ConsentRecord(**v) for k, v in data.items()}
