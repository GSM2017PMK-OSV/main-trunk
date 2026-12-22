from __future__ import annotations
import numpy as np
from typing import List, Dict, Any

class SingularityMonitor:
    """
    Отслеживает признаки 'сингулярного' ускорения:
    - рост лучшего фитнеса
    - рост новизны
    - ускорение (вторая производная) метрик
    """
    def __init__(self, window: int = 20,
                 improvement_threshold: float = 0.05,
                 novelty_threshold: float = 0.75):
        self.window = window
        self.improvement_threshold = improvement_threshold
        self.novelty_threshold = novelty_threshold
        self.best_history: List[float] = []
        self.novelty_history: List[float] = []
        self.events: List[Dict[str, Any]] = []

    def update(self, best: float, novelty: float) -> Dict[str, Any]:
        self.best_history.append(best)
        self.novelty_history.append(novelty)
        signal = self._detect()
        if signal["singular"]:
            self.events.append(signal)
        return signal

    def _detect(self) -> Dict[str, Any]:
        if len(self.best_history) < self.window:
            return {"singular": False, "reason": "warmup"}
        b = np.array(self.best_history[-self.window:])
        n = np.array(self.novelty_history[-self.window:])
        # первая и вторая производные (ускорение)
        db = np.gradient(b)
        d2b = np.gradient(db)
        dn = np.gradient(n)
        accel = float(np.mean(d2b[-5:]))
        growth = float((b[-1] - b[0]) / (abs(b[0]) + 1e-9))
        nov = float(np.mean(n[-5:]))
        singular = (accel > 0 and growth > self.improvement_threshold
                    and nov > self.novelty_threshold)
        return {"singular": bool(singular), "growth": growth,
                "accel": accel, "novelty": nov}

    def summary(self) -> Dict[str, Any]:
        return {"events": len(self.events),
                "last": self.events[-1] if self.events else None}
