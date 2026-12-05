"""Защита от снайперов: контрснайперская борьба."""
from dataclasses import dataclass, field

@dataclass
class SniperDefense:
    counter_snipers: int = 2
    detection_range_m: float = 1500
    camouflage: float = 0.8

    def counter_snipe(self) -> dict:
        """Обнаружение и подавление снайпера."""
        detected = self.camouflage < 0.9
        neutralized = detected and self.counter_snipers > 0
        return {"blocked": neutralized, "detected": detected,
                "range_m": self.detection_range_m}
