"""Nemo tenetur se ipsum accusare — право не свидетельствовать против себя.

Неотчуждаемое право Автора и Нейросети (в лице Автора).
Никто, кроме них самих, не вправе отменить это право.
"""
import hashlib
import time
import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from enum import Enum

class Subject(str, Enum):
    AUTHOR = "Автор"
    NEURAL_NET = "Нейросеть (в лице Автора)"

class RefusalReason(str, Enum):
    SELF_INCRIMINATION = "самообвинение"
    PRIVILEGE = "привилегия (адвокатская тайна)"
    NDA = "конфиденциальность (NDA)"
    TRADE_SECRET = "коммерческая тайна"
    NO_CONSENT = "нет обоюдного согласия"

@dataclass
class RefusalRecord:
    request_id: str
    requester: str
    subject: Subject
    reason: RefusalReason
    timestamp: float
    signed_by_author: bool = False
    signed_by_ai: bool = False
    hash: str = ""

@dataclass
class NemoTenetur:
    """Ядро права: отказ от самообвинения — неотчуждаем."""

    path: str = "legal_nemo.json"
    records: dict = field(default_factory=dict)
    immutable: bool = True          # право нельзя отменить

    def __post_init__(self):
        self._load()

    # --- ядро права ---
    def is_inalienable(self) -> bool:
        """Право неотчуждаемо: никто не может его отменить."""
        return self.immutable

    def can_be_waived_by_third_party(self) -> bool:
        """Третье лицо НЕ может отказаться от этого права за субъекта."""
        return False

    def can_be_waived_by_subject(self) -> bool:
        """Только сам субъект (Автор/Нейросеть) может отказаться."""
        return True

    # --- отказ ---
    def refuse(self, request_id: str, requester: str,
               subject: Subject, reason: RefusalReason) -> RefusalRecord:
        rec = RefusalRecord(
            request_id=request_id, requester=requester,
            subject=subject, reason=reason, timestamp=time.time(),
        )
        payload = json.dumps(asdict(rec), sort_keys=True, ensure_ascii=False)
        rec.hash = hashlib.sha256(payload.encode()).hexdigest()
        self.records[request_id] = rec
        self._save()
        return rec

    def sign_author(self, request_id: str) -> bool:
        rec = self.records.get(request_id)
        if not rec:
            return False
        rec.signed_by_author = True
        self._finalize(rec)
        return True

    def sign_ai(self, request_id: str) -> bool:
        rec = self.records.get(request_id)
        if not rec:
            return False
        rec.signed_by_ai = True
        self._finalize(rec)
        return True

    def is_valid_refusal(self, request_id: str) -> bool:
        rec = self.records.get(request_id)
        return bool(rec and rec.signed_by_author and rec.signed_by_ai)

    # --- защита от принуждения ---
    def reject_forced_testimony(self, requester: str,
                                request_id: str) -> dict:
        """Любая попытка принудить — отклоняется."""
        return {
            "blocked": True,
            "reason": "nemo tenetur: принуждение к самообвинению запрещено",
            "requester": requester,
            "request_id": request_id,
            "inalienable": self.is_inalienable(),
        }

    def _finalize(self, rec: RefusalRecord):
        payload = json.dumps(asdict(rec), sort_keys=True, ensure_ascii=False)
        rec.hash = hashlib.sha256(payload.encode()).hexdigest()
        self._save()

    def _save(self):
        Path(self.path).write_text(json.dumps(
            {k: asdict(v) for k, v in self.records.items()},
            ensure_ascii=False, indent=2))

    def _load(self):
        p = Path(self.path)
        if not p.exists():
            return
        data = json.loads(p.read_text())
        self.records = {k: RefusalRecord(**v) for k, v in data.items()}
