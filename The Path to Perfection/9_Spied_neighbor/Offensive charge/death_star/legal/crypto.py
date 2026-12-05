"""Криптография: Ed25519 подписи, шифрование лицензий."""
import hashlib
import json
import os
import base64
from dataclasses import dataclass, asdict

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey, Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives import serialization
    _HAS_CRYPTO = True
except ImportError:
    _HAS_CRYPTO = False

@dataclass
class SignedLicense:
    payload: dict
    signature: str
    public_key: str

class CryptoLayer:
    """Ed25519: подпись лицензий и согласий (неотрицаемая)."""

    def __init__(self, private_key_hex: str | None = None):
        if not _HAS_CRYPTO:
            raise ImportError("pip install cryptography")
        if private_key_hex:
            raw = bytes.fromhex(private_key_hex)
            self.private = Ed25519PrivateKey.from_private_bytes(raw)
        else:
            self.private = Ed25519PrivateKey.generate()
        self.public = self.private.public_key()

    def public_key_hex(self) -> str:
        return self.public.public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        ).hex()

    def sign(self, payload: dict) -> SignedLicense:
        data = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        sig = self.private.sign(data)
        return SignedLicense(
            payload=payload,
            signature=base64.b64encode(sig).decode(),
            public_key=self.public_key_hex(),
        )

    @staticmethod
    def verify(signed: SignedLicense) -> bool:
        if not _HAS_CRYPTO:
            return False
        try:
            pub = Ed25519PublicKey.from_public_bytes(
                bytes.fromhex(signed.public_key))
            data = json.dumps(signed.payload, sort_keys=True,
                              ensure_ascii=False).encode()
            sig = base64.b64decode(signed.signature)
            pub.verify(sig, data)
            return True
        except Exception:
            return False

    def export_private(self) -> str:
        return self.private.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        ).hex()
