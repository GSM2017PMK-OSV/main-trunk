"""Сведение NP → P: регистрация сводимостей под допущением P=NP."""
from dataclasses import dataclass, field
from .certificate import ComplexityClass

@dataclass
class Reduction:
    source: str
    target: str
    poly_time: bool
    depends_on: str | None = None
    notes: str = ""

@dataclass
class ReductionRegistry:
    reductions: list = field(default_factory=list)

    def add(self, r: Reduction) -> None:
        self.reductions.append(r)

    def chain(self, src: str, dst: str) -> list[Reduction] | None:
        """Поиск цепочки сведений src → dst."""
        adj = {}
        for r in self.reductions:
            adj.setdefault(r.source, []).append(r)
        stack = [(src, [])]
        while stack:
            node, path = stack.pop()
            if node == dst:
                return path
            for r in adj.get(node, []):
                stack.append((r.target, path + [r]))
        return None

    def is_poly_chain(self, src: str, dst: str,
                      assume_p_eq_np: bool = False) -> bool:
        path = self.chain(src, dst)
        if not path:
            return False
        for r in path:
            if not r.poly_time:
                return False
            if r.depends_on and not assume_p_eq_np:
                return False
        return True
