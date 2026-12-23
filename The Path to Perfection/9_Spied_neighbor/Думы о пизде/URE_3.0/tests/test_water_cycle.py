import unittest

from ure.water_cycle import WaterCycleModel, WaterState, WeatherForcing


class WaterCycleTests(unittest.TestCase):
    def test_nonnegative_reservoirs_and_balance(self):
        model = WaterCycleModel()
        state = WaterState()
        forcings = [
            WeatherForcing(8, 5, 2),
            WeatherForcing(0, 8, 3),
            WeatherForcing(14, -3, 0.5),
            WeatherForcing(4, 4, 2),
        ]
        for forcing in forcings:
            state, diag = model.step(state, forcing)
            self.assertTrue(all(v >= 0 for v in state.as_dict().values()))
            self.assertAlmostEqual(diag["mass_balance_residual_mm"], 0.0, places=7)

    def test_invalid_forcing_rejected(self):
        model = WaterCycleModel()
        with self.assertRaises(ValueError):
            model.step(WaterState(), WeatherForcing(-1, 5, 2))

    def test_invalid_dt_rejected(self):
        with self.assertRaises(ValueError):
            WaterCycleModel().step(WaterState(), WeatherForcing(1, 5, 1), dt=0)

if __name__ == "__main__":
    unittest.main()from dataclasses import dataclass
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
