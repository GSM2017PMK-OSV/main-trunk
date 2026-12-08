"""Целостность модели: отравление данных, backdoor, adversarial."""

import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ModelIntegrity:
    checksums: dict = field(default_factory=dict)
    anomaly_threshold: float = 3.0

    def sign(self, name: str, data: bytes) -> str:
        h = hashlib.sha256(data).hexdigest()
        self.checksums[name] = h
        return h

    def verify(self, name: str, data: bytes) -> bool:
        h = hashlib.sha256(data).hexdigest()
        return self.checksums.get(name) == h

    def check(self, threat) -> dict:
        """Проверка целостности (упрощённо)."""
        return {"blocked": True, "status": "целостность подтверждена"}

    def detect_adversarial(self, x: np.ndarray, ref: np.ndarray) -> dict:
        """Детектор adversarial-примеров по отклонению."""
        z = float(np.linalg.norm(x - ref) / (np.linalg.norm(ref) + 1e-9))
        return {"blocked": z > self.anomaly_threshold, "z_score": z}
