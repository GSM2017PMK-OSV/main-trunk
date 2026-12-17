"""Health monitor: отслеживание «здоровья» сенсоров."""
import numpy as np

class SensorHealth:
    def __init__(self, name: str, window: int = 100):
        self.name = name
        self.window = window
        self.residuals: list[float] = []
        self.failures = 0
        self.status = "OK"

    def record(self, residual_norm: float, threshold: float = 5.0):
        self.residuals.append(residual_norm)
        if len(self.residuals) > self.window:
            self.residuals.pop(0)
        if residual_norm > threshold:
            self.failures += 1
        self._update_status()

    def _update_status(self):
        if len(self.residuals) < 10:
            self.status = "WARMUP"
            return
        mean_res = np.mean(self.residuals)
        if mean_res > 3.0:
            self.status = "FAIL"
        elif mean_res > 1.5:
            self.status = "DEGRADED"
        else:
            self.status = "OK"

    @property
    def confidence(self) -> float:
        return {"OK": 1.0, "DEGRADED": 0.5, "FAIL": 0.0, "WARMUP": 0.8}[self.status]


class HealthMonitor:
    def __init__(self):
        self.sensors: dict[str, SensorHealth] = {}

    def register(self, name: str):
        self.sensors[name] = SensorHealth(name)

    def record(self, name: str, residual: float):
        if name not in self.sensors:
            self.register(name)
        self.sensors[name].record(residual)

    def confidence(self, name: str) -> float:
        return self.sensors.get(name, SensorHealth(name)).confidence

    def report(self) -> dict:
        return {n: dict(status=s.status, conf=s.confidence,
                        failures=s.failures)
                for n, s in self.sensors.items()}
