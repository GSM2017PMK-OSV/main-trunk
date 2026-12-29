"""Память решений — основа обучения."""
from dataclasses import dataclass, asdict, field
from typing import List
import json, time


@dataclass
class Episode:
    t: float
    params: dict
    shares: List[float]
    t_wash: float
    c_after: float
    objective: float
    sheep_safe: bool
    reward: float = 0.0


class Memory:
    def __init__(self, path: str = "memory.jsonl"):
        self.path = path
        self.episodes: List[Episode] = []

    def add(self, ep: Episode):
        self.episodes.append(ep)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")

    def recent(self, n: int = 50) -> List[Episode]:
        return self.episodes[-n:]

    def load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self.episodes = [Episode(**json.loads(l)) for l in f if l.strip()]
        except FileNotFoundError:
            pass
        return self
