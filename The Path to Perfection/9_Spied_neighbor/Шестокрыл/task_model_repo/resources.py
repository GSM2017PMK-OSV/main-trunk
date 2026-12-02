from .models import Task


def resource_demand(tasks: list[Task]) -> dict[str, float]:
    demand: dict[str, float] = {}
    for task in tasks:
        for sl in task.slices:
            if sl.completed >= 1:
                continue
            for resource, amount in sl.resource_needs.items():
                demand[resource] = demand.get(resource, 0.0) + sl.remaining * amount
    return demand


def resource_deficit(tasks: list[Task], available: dict[str, float]) -> dict[str, float]:
    demand = resource_demand(tasks)
    return {
        resource: max(0.0, demand.get(resource, 0.0) - available.get(resource, 0.0))
        for resource in set(demand) | set(available)
    }


def budget_deficit(task) -> float:
    remaining_budget = sum(sl.remaining * sl.budget for sl in task.slices)
    available_budget = sum(sl.budget for sl in task.slices if sl.completed < 1)
    return max(0.0, remaining_budget - available_budget)
