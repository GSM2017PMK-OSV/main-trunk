from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Source:
    id: str
    cost: float
    time: float
    effort: float
    reliability: float
    independence: float
    error_risk: float
    coverage: float
    verifiability: float
    failure_probability: float = 0.0


@dataclass
class Expert:
    id: str
    cost: float
    time: float
    competence: float
    error_risk: float
    coverage: float


@dataclass
class Task:
    states: List[str]
    actions: List[str]
    prior: np.ndarray
    loss: np.ndarray
    needs: List[str]
    deadline: float
    budget: float
    effort_limit: float
    quality_min: float
    risk_limit: float

    def __post_init__(self):
        self.prior = np.asarray(self.prior, dtype=float)
        self.loss = np.asarray(self.loss, dtype=float)
        assert self.prior.shape == (len(self.states),)
        assert self.loss.shape == (len(self.actions), len(self.states))
        assert abs(self.prior.sum() - 1) < 1e-9
        assert (self.loss >= 0).all()


class URM:
    def __init__(self, task: Task, sources: List[Source], experts: List[Expert] = None):
        self.task = task
        self.sources = {s.id: s for s in sources}
        self.experts = {e.id: e for e in (experts or [])}
        self.belief = task.prior.copy()
        self.history = []
        self.used = []
        self.spent = 0.0
        self.elapsed = 0.0
        self.effort = 0.0

    def normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.maximum(x, 0)
        return x / x.sum()

    def update(self, source_id: str, likelihood: np.ndarray) -> np.ndarray:
        s = self.sources[source_id]
        likelihood = np.asarray(likelihood, dtype=float)
        assert likelihood.shape == (len(self.task.states),)
        assert (likelihood >= 0).all()
        denom = float((likelihood * self.belief).sum())
        if denom <= 0:
            raise ValueError("Observation has zero probability under current belief")
        posterior = likelihood * self.belief / denom
        self.belief = self.normalize(s.reliability * posterior + (1 - s.reliability) * self.belief)
        self.used.append(source_id)
        self.spent += s.cost
        self.elapsed += s.time
        self.effort += s.effort
        self.history.append((source_id, likelihood.tolist()))
        return self.belief

    def expected_loss(self, belief: np.ndarray = None) -> float:
        b = self.belief if belief is None else belief
        return float((self.task.loss * b).min(axis=0).min())

    def best_action(self, belief: np.ndarray = None) -> Tuple[str, float]:
        b = self.belief if belief is None else belief
        risks = (self.task.loss * b).sum(axis=1)
        i = int(np.argmin(risks))
        return self.task.actions[i], float(risks[i])

    def full_cost(
        self,
        s: Source,
        time_weight=1.0,
        effort_weight=1.0,
        risk_weight=1.0,
        deadline_penalty=10.0,
        verifiability_discount=1.0,
    ) -> float:
        late = max(0.0, s.time - (self.task.deadline - self.elapsed))
        return (
            s.cost
            + time_weight * s.time
            + effort_weight * s.effort
            + risk_weight * s.error_risk
            + deadline_penalty * late
            - verifiability_discount * s.verifiability
        )

    def evi(self, source_id: str, likelihood: np.ndarray, **cost_kwargs) -> float:
        s = self.sources[source_id]
        base = self.expected_loss()
        lik = np.asarray(likelihood, dtype=float)
        denom = float((lik * self.belief).sum())
        if denom <= 0:
            return 0.0
        posterior = lik * self.belief / denom
        posterior = self.normalize(s.reliability * posterior + (1 - s.reliability) * self.belief)
        after = float((self.task.loss * posterior).min(axis=0).min())
        return max(0.0, base - after)

    def feasible(self) -> bool:
        return (
            self.elapsed <= self.task.deadline
            and self.spent <= self.task.budget
            and self.effort <= self.task.effort_limit
        )

    def critical_needs_covered(self, coverage_map: Dict[str, List[str]]) -> bool:
        covered = set()
        for sid in self.used:
            covered.update(coverage_map.get(sid, []))
        return all(n in covered for n in self.task.needs)

    def can_finish(self, coverage_map: Dict[str, List[str]], quality: float, critical_risk: float) -> bool:
        return (
            self.feasible()
            and self.critical_needs_covered(coverage_map)
            and quality >= self.task.quality_min
            and critical_risk <= self.task.risk_limit
        )

    def snapshot(self) -> Dict:
        action, loss = self.best_action()
        return {
            "belief": self.belief.tolist(),
            "best_action": action,
            "expected_loss": loss,
            "spent": self.spent,
            "elapsed": self.elapsed,
            "effort": self.effort,
            "used": self.used,
            "feasible": self.feasible(),
        }
