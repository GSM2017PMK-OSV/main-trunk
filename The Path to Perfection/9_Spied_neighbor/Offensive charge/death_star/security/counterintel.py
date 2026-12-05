"""Контрразведка: внутренние и внешние угрозы.

- внешняя: шпионаж, диверсанты, атаки на API
- внутренняя: утечки, предательство, отравление данных
"""
from dataclasses import dataclass, field
from .smersh import Smersh

@dataclass
class CounterIntel:
    smersh: Smersh = field(default_factory=Smersh)
    signatures: set = field(default_factory=set)

    def add_signature(self, sig: str) -> None:
        """Сигнатура известной угрозы."""
        self.signatures.add(sig)

    def detect(self, threat) -> dict:
        """Обнаружение по сигнатурам + СМЕРШ."""
        sig = getattr(threat, "value", str(threat))
        known = sig in self.signatures
        inner = self.smersh.detect(threat)
        return {"blocked": known or inner["blocked"],
                "signature": known, "inner": inner}

    def scan_api(self, payload: str) -> dict:
        """Сканирование API-запроса на атаку."""
        suspicious = ["DROP", "exec", "../", "{{", "<script>"]
        hits = [s for s in suspicious if s in payload]
        return {"blocked": bool(hits), "hits": hits}
