from dataclasses import dataclass
from math import exp
from typing import Any

@dataclass
class MemoryRecord:
    key: str
    value: Any
    timestamp: float
    quality: float = 1.0
    reliability: float = 1.0
    decay_rate: float = 0.01
    critical: bool = False

    def score(self, now: float) -> float:
        if self.critical:
            return self.quality * self.reliability
        age = max(0.0, now - self.timestamp)
        return self.quality * self.reliability * exp(-self.decay_rate * age)

class MemoryStore:
    def __init__(self):
        self._records: dict[str, MemoryRecord] = {}

    def put(self, record: MemoryRecord) -> None:
        self._records[record.key] = record

    def get(self, key: str) -> MemoryRecord | None:
        return self._records.get(key)

    def relevant(self, now: float, threshold: float = 0.0) -> list[MemoryRecord]:
        return sorted(
            (r for r in self._records.values() if r.score(now) >= threshold),
            key=lambda r: r.score(now), reverse=True
        )
