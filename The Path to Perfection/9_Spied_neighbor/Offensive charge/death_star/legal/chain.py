"""Локальная блокчейн-цепочка: Merkle-дерево + PoW."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Block:
    index: int
    timestamp: float
    data: dict
    prev_hash: str
    nonce: int = 0
    merkle_root: str = ""
    hash: str = ""


@dataclass
class LocalChain:
    """Локальная цепочка (для неотрицаемости внутри организации)."""

    difficulty: int = 3
    path: str = "legal_chain.jsonl"
    blocks: list = field(default_factory=list)

    def __post_init__(self):
        self._load()

    def _hash_block(self, b: Block) -> str:
        payload = json.dumps(
            {
                "index": b.index,
                "timestamp": b.timestamp,
                "data": b.data,
                "prev_hash": b.prev_hash,
                "nonce": b.nonce,
                "merkle_root": b.merkle_root,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def _merkle(self, items: list[str]) -> str:
        if not items:
            return hashlib.sha256(b"").hexdigest()
        layer = [hashlib.sha256(i.encode()).hexdigest() for i in items]
        while len(layer) > 1:
            if len(layer) % 2:
                layer.append(layer[-1])
            layer = [hashlib.sha256((layer[i] + layer[i + 1]).encode()).hexdigest() for i in range(0, len(layer), 2)]
        return layer[0]

    def _pow(self, b: Block) -> Block:
        target = "0" * self.difficulty
        while True:
            h = self._hash_block(b)
            if h.startswith(target):
                b.hash = h
                return b
            b.nonce += 1

    def add(self, data: dict) -> Block:
        prev = self.blocks[-1].hash if self.blocks else "GENESIS"
        items = [json.dumps(data, sort_keys=True, ensure_ascii=False)]
        b = Block(
            index=len(self.blocks),
            timestamp=time.time(),
            data=data,
            prev_hash=prev,
            merkle_root=self._merkle(items),
        )
        b = self._pow(b)
        self.blocks.append(b)
        self._save()
        return b

    def verify(self) -> bool:
        prev = "GENESIS"
        for b in self.blocks:
            if b.prev_hash != prev:
                return False
            h = self._hash_block(b)
            if h != b.hash or not h.startswith("0" * self.difficulty):
                return False
            prev = b.hash
        return True

    def _save(self):
        with Path(self.path).open("a", encoding="utf-8") as f:
            for b in self.blocks[-1:]:
                f.write(json.dumps(asdict(b), ensure_ascii=False) + "\n")

    def _load(self):
        p = Path(self.path)
        if not p.exists():
            return
        self.blocks = [Block(**json.loads(line)) for line in p.read_text().strip().splitlines() if line]
