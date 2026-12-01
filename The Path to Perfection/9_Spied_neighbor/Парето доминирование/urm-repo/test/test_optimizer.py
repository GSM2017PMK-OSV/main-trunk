from urm import URM, Source, Task, optimize


def test_optimizer_returns_feasible_plan():
    task = Task(["ok", "risk"], ["proceed", "wait"], [0.5, 0.5], [[0, 10], [2, 0]], ["facts"], 10, 100, 10, 0.8, 0.2)
    src = Source("doc", 1, 1, 1, 0.9, 1, 0.05, 1, 0.8)
    model = URM(task, [src])
    result = optimize(model, {"doc": [0.9, 0.1]}, {"doc": ["facts"]})
    assert result["feasible"]
    assert result["needs_covered"]
    assert result["action"] in task.actions
    assert result["total_cost"] >= 0
