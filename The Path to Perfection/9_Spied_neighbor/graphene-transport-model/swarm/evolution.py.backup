from __future__ import annotations
import numpy as np
from typing import Dict, Any, List
from .swarm import Swarm
from .singularity import SingularityMonitor

class ContinuousEvolution:
    """
    Непрерывное сингулярное развитие роя:
    цикл step → monitor → adapt → repeat.
    """
    def __init__(self, swarm: Swarm, monitor: SingularityMonitor | None = None,
                 max_cycles: int = 1000):
        self.swarm = swarm
        self.monitor = monitor or SingularityMonitor()
        self.max_cycles = max_cycles
        self.log: List[Dict[str, Any]] = []

    def run(self, cycles: int | None = None) -> List[Dict[str, Any]]:
        cycles = cycles or self.max_cycles
        for _ in range(cycles):
            res = self.swarm.step()
            novelty = float(np.std([a.genome.params for a in self.swarm.agents]))
            sig = self.monitor.update(res["best"], novelty)
            self.log.append({"gen": res["generation"], "best": res["best"],
                             "novelty": novelty, "singular": sig["singular"]})
            self._adapt(sig)
        return self.log

    def _adapt(self, sig: Dict[str, Any]) -> None:
        """Адаптация параметров при приближении к сингулярности."""
        if sig.get("singular"):
            # ускоряем мутации и расширяем исследование
            self.swarm.mutation_rate = min(0.5, self.swarm.mutation_rate * 1.1)
            self.swarm.crossover_rate = min(0.7, self.swarm.crossover_rate * 1.05)
        else:
            # стабилизация
            self.swarm.mutation_rate = max(0.05, self.swarm.mutation_rate * 0.99)
