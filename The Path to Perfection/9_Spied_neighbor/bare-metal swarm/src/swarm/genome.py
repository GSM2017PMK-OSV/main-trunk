"""CRDT genome: Merkle-DAG, semilattice merge."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class Patch:
    """A patch entry in the genome."""

    id: str
    code: str
    parents: tuple[str, ...] = ()

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(self.code.encode())
        for p in self.parents:
            h.update(p.encode())
        return h.hexdigest()


@dataclass
class Genome:
    """Local view of the collective genome (CRDT set of patches)."""

    patches: dict[str, Patch] = field(default_factory=dict)

    def add(self, patch: Patch) -> None:
        self.patches[patch.id] = patch

    def __contains__(self, patch_id: str) -> bool:
        return patch_id in self.patches

    def __len__(self) -> int:
        return len(self.patches)


def merge_genomes(a: Genome, b: Genome) -> Genome:
    """CRDT merge: union of patch sets (idempotent, commutative, associative)."""
    merged = Genome(patches=dict(a.patches))
    for pid, p in b.patches.items():
        if pid not in merged.patches:
            merged.patches[pid] = p
    return merged


def verify_dag(genome: Genome) -> bool:
    """Check that all parent references exist in the genome."""
    for p in genome.patches.values():
        for parent in p.parents:
            if parent not in genome.patches:
                return False
    return True
