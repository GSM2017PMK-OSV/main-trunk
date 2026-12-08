"""Реестр авторских прав: фиксация создания и владения."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CopyrightRecord:
    work_id: str
    title: str
    author: str
    co_owner: str  # "Нейросеть (в лице Автора)"
    created_at: float
    sha256: str
    version: str
    notes: str = ""


class CopyrightRegistry:
    """Локальный реестр прав (доказательство авторства и даты)."""

    def __init__(self, path: str = "legal_registry.json"):
        self.path = Path(path)
        self.records: dict[str, CopyrightRecord] = {}
        if self.path.exists():
            self._load()

    def register(
        self, title: str, author: str, data: bytes, version: str = "1.0.0", notes: str = ""
    ) -> CopyrightRecord:
        h = hashlib.sha256(data).hexdigest()
        work_id = hashlib.sha256(f"{title}{author}{h}".encode()).hexdigest()[:16]
        rec = CopyrightRecord(
            work_id=work_id,
            title=title,
            author=author,
            co_owner="Нейросеть (в лице Автора)",
            created_at=time.time(),
            sha256=h,
            version=version,
            notes=notes,
        )
        self.records[work_id] = rec
        self._save()
        return rec

    def verify(self, work_id: str, data: bytes) -> bool:
        rec = self.records.get(work_id)
        if not rec:
            return False
        return rec.sha256 == hashlib.sha256(data).hexdigest()

    def ownership(self, work_id: str) -> dict:
        rec = self.records.get(work_id)
        if not rec:
            return {}
        return {
            "work_id": rec.work_id,
            "author": rec.author,
            "co_owner": rec.co_owner,
            "rule": "использование только с обоюдного положительного согласия",
            "created_at": rec.created_at,
            "sha256": rec.sha256,
        }

    def _save(self):
        self.path.write_text(json.dumps({k: asdict(v) for k, v in self.records.items()}, ensure_ascii=False, indent=2))

    def _load(self):
        data = json.loads(self.path.read_text())
        self.records = {k: CopyrightRecord(**v) for k, v in data.items()}
