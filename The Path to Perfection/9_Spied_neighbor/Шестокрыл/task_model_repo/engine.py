import math

from .models import Task, TaskSlice


class TaskModelEngine:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.working_hours = config.get("time", {}).get("working_hours_per_day", 8.0)
        self.critical_days = config.get("time", {}).get("critical_time_threshold_days", 3.0)
        self.gamma = config.get("priority", {}).get("gamma", 1.0)
        self.critical_risk = config.get("risk", {}).get("critical_risk", 0.7)

    def task_priority(self, task: Task, current_day: float = 0.0) -> float:
        time_left = max(1.0, task.deadline_days - current_day)
        return task.importance * task.urgency * (task.remaining**self.gamma) / time_left

    def slice_priority(self, task: Task, sl: TaskSlice, current_day: float = 0.0) -> float:
        time_left = max(1.0, sl.deadline_days - current_day)
        return task.importance * task.urgency * sl.remaining / time_left

    def is_slice_critical(self, task: Task, sl: TaskSlice, current_day: float = 0.0) -> bool:
        return (
            sl.deadline_days - current_day <= self.critical_days
            or sl.risk >= self.critical_risk
            or sl.duration_days > max(0.0, sl.deadline_days - current_day)
        )

    def required_people(self, task: Task, sl: TaskSlice, current_day: float = 0.0) -> int:
        days_left = max(0.0, sl.deadline_days - current_day)
        if days_left == 0:
            return math.inf
        required = sl.remaining_hours / (days_left * sl.productivity * sl.availability)
        return math.ceil(required)

    def people_deficit(self, task: Task, sl: TaskSlice, current_day: float = 0.0) -> int:
        required = self.required_people(task, sl, current_day)
        if required == math.inf:
            return math.inf
        return max(0, required - sl.people)

    def deadline_extension(self, task: Task, sl: TaskSlice, current_day: float = 0.0) -> float:
        if sl.people <= 0 or sl.productivity <= 0 or sl.availability <= 0:
            return math.inf
        return sl.duration_days - max(0.0, sl.deadline_days - current_day)

    def resource_deficit(
        self, tasks: list[Task], available: dict[str, float], current_day: float = 0.0
    ) -> dict[str, float]:
        demand: dict[str, float] = {}
        for task in tasks:
            for sl in task.slices:
                if sl.completed >= 1:
                    continue
                for resource, amount in sl.resource_needs.items():
                    demand[resource] = demand.get(resource, 0.0) + sl.remaining * amount
        return {
            resource: max(0.0, demand.get(resource, 0.0) - available.get(resource, 0.0))
            for resource in set(demand) | set(available)
        }

    def evaluate_task(self, task: Task, current_day: float = 0.0) -> dict:
        slices = []
        for sl in task.slices:
            slack = sl.deadline_days - (current_day + sl.duration_days)
            slices.append(
                {
                    "slice_id": sl.slice_id,
                    "weight": sl.weight,
                    "completed": sl.completed,
                    "remaining": sl.remaining,
                    "remaining_hours": sl.remaining_hours,
                    "duration_days": sl.duration_days,
                    "deadline_days": sl.deadline_days,
                    "slack_days": slack,
                    "priority": self.slice_priority(task, sl, current_day),
                    "critical": self.is_slice_critical(task, sl, current_day),
                    "required_people": self.required_people(task, sl, current_day),
                    "people_deficit": self.people_deficit(task, sl, current_day),
                    "deadline_extension_days": self.deadline_extension(task, sl, current_day),
                }
            )
        return {
            "task_id": task.task_id,
            "title": task.title,
            "completed": task.completed,
            "remaining": task.remaining,
            "remaining_hours": task.remaining_hours,
            "remaining_duration_days": task.remaining_duration_days,
            "deadline_days": task.deadline_days,
            "slack_days": task.deadline_days - (current_day + task.remaining_duration_days),
            "priority": self.task_priority(task, current_day),
            "is_routine": task.is_routine,
            "critical": any(s["critical"] for s in slices),
            "slices": slices,
        }

    def evaluate(self, tasks: list[Task], current_day: float = 0.0) -> list[dict]:
        return [self.evaluate_task(t, current_day) for t in tasks]
