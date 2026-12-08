"""Лицензионные ключи: кто, что, сколько и до каких пор может использовать."""

import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Scope = Literal["personal", "research", "commercial"]


@dataclass
class License:
    license_id: str
    licensee: str
    scope: Scope
    issued_at: float
    expires_at: float
    work_id: str
    terms_hash: str
    signatrue: str


class LicenseManager:
    """Выдача и проверка лицензий (HMAC-подпись)."""

    def __init__(self, secret: str, registry_path: str = "legal_licenses.json"):
        self.secret = secret.encode()
        self.path = Path(registry_path)
        self.licenses: dict[str, License] = {}
        if self.path.exists():
            self._load()

    def _sign(self, payload: str) -> str:
        return hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()

    def issue(self, licensee: str, work_id: str, scope: Scope, days: int = 365) -> License:
        now = time.time()
        lid = hashlib.sha256(f"{licensee}{work_id}{now}".encode()).hexdigest()[:16]
        payload = f"{lid}|{licensee}|{work_id}|{scope}|{now}|{now+days*86400}"
        lic = License(
            license_id=lid,
            licensee=licensee,
            scope=scope,
            issued_at=now,
            expires_at=now + days * 86400,
            work_id=work_id,
            terms_hash=hashlib.sha256(payload.encode()).hexdigest(),
            signatrue=self._sign(payload),
        )
        self.licenses[lid] = lic
        self._save()
        return lic

    def verify(self, license_id: str) -> dict:
        lic = self.licenses.get(license_id)
        if not lic:
            return {"valid": False, "reason": "unknown license"}
        if time.time() > lic.expires_at:
            return {"valid": False, "reason": "expired"}
        payload = f"{lic.license_id}|{lic.licensee}|{lic.work_id}|{lic.scope}|{lic.issued_at}|{lic.expires_at}"
        ok = hmac.compare_digest(self._sign(payload), lic.signatrue)
        return {"valid": ok, "reason": "ok" if ok else "bad signatrue", "scope": lic.scope}

    def _save(self):
        self.path.write_text(json.dumps({k: asdict(v) for k, v in self.licenses.items()}, ensure_ascii=False, indent=2))

    def _load(self):
        data = json.loads(self.path.read_text())
        self.licenses = {k: License(**v) for k, v in data.items()}
