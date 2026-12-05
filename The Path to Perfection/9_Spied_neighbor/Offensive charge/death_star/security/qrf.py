"""QRF: быстрое реагирование на прорыв (диверсанты)."""
from dataclasses import dataclass, field

@dataclass
class QuickReactionForce:
    units: int = 3
    readiness: float = 0.9

    def neutralize(self, threat) -> dict:
        """Нейтрализация диверсанта/прорыва."""
        if self.readiness > 0.7:
            return {"blocked": True, "units": self.units,
                    "status": "нейтрализован"}
        return {"blocked": False, "status": "требуется подкрепление"}
