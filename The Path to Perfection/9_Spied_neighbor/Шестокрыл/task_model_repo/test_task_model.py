import math
from task_model.models import Task, TaskSlice
from task_model.engine import TaskModelEngine
from task_model.resources import resource_deficit
from task_model.scheduling import sequential_finish_day, critical_path_finish_day


def make_task():
    return Task(
        task_id="t1",
        title="Проект",
        deadline_days=10,
        importance=9,
        urgency=7,
        slices=[
            TaskSlice("analysis", 0.3, 12, 5, 1, 8, 1.0, 1000, 0.2, 1.0),
            TaskSlice("development", 0.4, 64, 15, 2, 8, 1.0, 20000, 0.4, 0.5, ["analysis"]),
            TaskSlice("testing", 0.2, 16, 20, 1, 8, 1.0, 3000, 0.3, 0.0, ["development"]),
            TaskSlice("delivery", 0.1, 8, 22, 1, 8, 1.0, 500, 0.1, 0.0, ["testing"]),
        ],
    )


def test_task_is_one():
    task = make_task()
    assert task.completed == 0.5
    assert task.remaining == 0.5


def test_time_calculation():
    task = make_task()
    assert math.isclose(task.remaining_hours, 16.8)
    assert math.isclose(task.remaining_duration_days, 1.3)


def test_critical_path():
    task = make_task()
    finish = critical_path_finish_day(task, 0.0)
    assert finish > 0


def test_resource_deficit():
    task = make_task()
    deficit = resource_deficit([task], {"developer": 1.0})
    assert deficit["developer"] >= 0


def test_priority_positive():
    task = make_task()
    engine = TaskModelEngine()
    assert engine.task_priority(task) > 0
