from urm import URM, Source, Task, optimize

def test_optimizer_returns_feasible_plan():
    task=Task(["ok","risk"],["proceed","wait"],[.5,.5],
              [[0,10],[2,0]],["facts"],10,100,10,.8,.2)
    src=Source("doc",1,1,1,.9,1,.05,1,.8)
    model=URM(task,[src])
    result=optimize(model,{"doc":[.9,.1]},{"doc":["facts"]})
    assert result["feasible"]
    assert result["needs_covered"]
    assert result["action"] in task.actions
    assert result["total_cost"]>=0
