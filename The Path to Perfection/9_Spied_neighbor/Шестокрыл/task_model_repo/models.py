import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Resource:
    name: str
    available: float
    unit: str = "unit"


@dataclass
class TaskSlice:
    slice_id: str
    weight: float
    hours: float
    deadline_days: float
    people: int = 1
    productivity: float = 8.0
    availability: float = 1.0
    budget: float = 0.0
    risk: float = 0.0
    completed: float = 0.0
    dependencies: List[str] = field(default_factory=list)
    resource_needs: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not 0 <= self.completed <= 1:
            raise ValueError("completed must be between 0 and 1")
        if self.weight <= 0:
            raise ValueError("slice weight must be positive")

    @property
    def remaining(self) -> float:
        return self.weight * (1 - self.completed)

    @property
    def remaining_hours(self) -> float:
        return self.remaining * self.hours

    @property
    def duration_days(self) -> float:
        denominator = self.people * self.productivity * self.availability
        if denominator <= 0:
            return math.inf
        return self.remaining_hours / denominator


@dataclass
class Task:
    task_id: str
    title: str
    deadline_days: float
    importance: float
    urgency: float
    value: float = 1.0
    period_days: Optional[float] = None
    slices: List[TaskSlice] = field(default_factory=list)

    def __post_init__(self):
        total = sum(s.weight for s in self.slices)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Task {self.task_id}: slice weights must sum to 1.0, got {total}")

    @property
    def completed(self) -> float:
        return sum(s.weight * s.completed for s in self.slices)

    @property
    def remaining(self) -> float:
        return 1.0 - self.completed

    @property
    def remaining_hours(self) -> float:
        return sum(s.remaining_hours for s in self.slices)

    @property
    def remaining_duration_days(self) -> float:
        return sum(s.duration_days for s in self.slices)

    @property
    def is_routine(self) -> bool:
        return self.period_days is not None

    @property
    def repeat_count(self) -> int:
        if not self.is_routine:
            return 0
        return max(0, int(self.period_days and self.period_days > 0))
