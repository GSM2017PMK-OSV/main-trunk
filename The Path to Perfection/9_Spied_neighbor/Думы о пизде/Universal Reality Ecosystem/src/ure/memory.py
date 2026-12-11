from dataclasses import asdict
from datetime import datetime, timezone
from math import exp
from .models import MemoryItem

class MemoryStore:
    """Small in-memory prototype. Replace with encrypted persistent storage for production."""
    def __init__(self):
        self._items: dict[str, MemoryItem] = {}

    def add(self, item: MemoryItem) -> str:
        self._items[item.item_id] = item
        return item.item_id

    def get(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def all(self, include_private: bool = False) -> list[MemoryItem]:
        return [x for x in self._items.values()
                if include_private or x.access == "shared"]

    @staticmethod
    def _age_days(timestamp: str, now: datetime) -> float:
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400.0)

    def retrieve(self, query: str, top_k: int = 5, decay: float = 0.01,
                 include_private: bool = False) -> list[tuple[MemoryItem, float]]:
        """Transparent lexical baseline; production should use vetted embeddings + ACL filtering."""
        if top_k <= 0:
            return []
        q_terms = set(query.lower().split())
        now = datetime.now(timezone.utc)
        scored = []
        for item in self.all(include_private=include_private):
            terms = set(item.content.lower().split())
            lexical = len(q_terms & terms) / max(1, len(q_terms | terms))
            age = self._age_days(item.timestamp, now)
            recency = exp(-decay * age)
            score = (0.65 * lexical + 0.35 * item.confidence) * recency
            scored.append((item, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

    def export_dicts(self) -> list[dict]:
        return [asdict(x) for x in self._items.values()]
