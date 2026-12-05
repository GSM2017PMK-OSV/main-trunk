"""Блокчейн-нотаризация: фиксация хешей авторства."""
import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from .chain import LocalChain

@dataclass
class NotaryRecord:
    record_id: str
    sha256: str
    timestamp: float
    chain_index: int
    chain_hash: str
    chain: str          # "local" | "public"
    tx_ref: str = ""    # ссылка на публичную транзакцию (если есть)

class Notary:
    """Нотаризация: локальная цепочка + опционально публичная."""

    def __init__(self, chain_path: str = "legal_chain.jsonl",
                 public_notary=None):
        self.chain = LocalChain(path=chain_path)
        self.public = public_notary  # объект с методом anchor(hash)->tx_ref

    def notarize(self, work_id: str, data: bytes,
                 title: str = "") -> NotaryRecord:
        h = hashlib.sha256(data).hexdigest()
        payload = {"work_id": work_id, "sha256": h,
                   "title": title, "ts": time.time()}
        block = self.chain.add(payload)
        tx_ref = ""
        if self.public is not None:
            tx_ref = self.public.anchor(h)
        return NotaryRecord(
            record_id=hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
            .hexdigest()[:16],
            sha256=h, timestamp=payload["ts"],
            chain_index=block.index, chain_hash=block.hash,
            chain="public" if tx_ref else "local", tx_ref=tx_ref,
        )

    def verify(self, record: NotaryRecord, data: bytes) -> bool:
        if hashlib.sha256(data).hexdigest() != record.sha256:
            return False
        if record.chain_index >= len(self.chain.blocks):
            return False
        b = self.chain.blocks[record.chain_index]
        return b.hash == record.chain_hash and self.chain.verify()

    def proof_of_existence(self, record: NotaryRecord) -> dict:
        b = self.chain.blocks[record.chain_index]
        return {
            "record_id": record.record_id,
            "sha256": record.sha256,
            "block_index": b.index,
            "block_hash": b.hash,
            "prev_hash": b.prev_hash,
            "merkle_root": b.merkle_root,
            "nonce": b.nonce,
            "chain_ok": self.chain.verify(),
        }
