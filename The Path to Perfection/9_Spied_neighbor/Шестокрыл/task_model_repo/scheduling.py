from .models import Task, TaskSlice


def sequential_finish_day(task: Task, current_day: float = 0.0) -> float:
    return current_day + task.remaining_duration_days


def critical_path_finish_day(task: Task, current_day: float = 0.0) -> float:
    slices = {s.slice_id: s for s in task.slices}
    memo: dict[str, float] = {}

    def finish(slice_id: str) -> float:
        if slice_id in memo:
            return memo[slice_id]
        sl = slices[slice_id]
        if sl.completed >= 1:
            memo[slice_id] = current_day
            return current_day
        start = current_day
        if sl.dependencies:
            start = max(finish(dep) for dep in sl.dependencies)
        result = start + sl.duration_days
        memo[slice_id] = result
        return result

    return max(finish(s.slice_id) for s in task.slices)


def routine_workload(task: Task, horizon_days: float) -> float:
    if not task.is_routine or not task.period_days:
        return 0.0
    repeats = int(horizon_days // task.period_days)
    return repeats * task.remaining_hours
