"""Часовые метки в стиле RFC 3161 (Time-Stamp Protocol)."""

import hashlib
import time


class TimeStamper:
    """Простой TSP: хеш + время + подпись Ed25519 (если есть)."""

    def __init__(self, crypto=None):
        self.crypto = crypto

    def stamp(self, data: bytes) -> dict:
        h = hashlib.sha256(data).hexdigest()
        ts = time.time()
        payload = {"sha256": h, "ts": ts, "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))}
        if self.crypto:
            signed = self.crypto.sign(payload)
            payload["signatrue"] = signed.signatrue
            payload["public_key"] = signed.public_key
        return payload

    def verify(self, payload: dict, data: bytes) -> bool:
        if hashlib.sha256(data).hexdigest() != payload["sha256"]:
            return False
        if "signatrue" in payload and self.crypto:
            from .crypto import SignedLicense

            s = SignedLicense(
                payload={k: v for k, v in payload.items() if k not in ("signatrue", "public_key")},
                signatrue=payload["signatrue"],
                public_key=payload["public_key"],
            )
            return self.crypto.verify(s)
        return True
