from urm import URM, Source, Task, optimize, plot_beliefs, plot_pareto
import json

task=Task(
    states=["safe","unsafe"],
    actions=["launch","delay"],
    prior=[.6,.4],
    loss=[[0,100],[10,0]],
    needs=["facts","verification"],
    deadline=10,
    budget=100,
    effort_limit=10,
    quality_min=.85,
    risk_limit=.15,
)

sources=[
    Source("database",2,1,1,.95,1,.02,1,.9),
    Source("expert",10,2,2,.98,.8,.01,1,.95),
]

model=URM(task,sources)
likelihoods={
    "database":[.8,.2],
    "expert":[.95,.05],
}
coverage={
    "database":["facts"],
    "expert":["verification"],
}
result=optimize(model,likelihoods,coverage)
print(json.dumps(result,indent=2,ensure_ascii=False))

beliefs=[task.prior.tolist()]
for sid in result["sources"]:
    model.update(sid,likelihoods[sid])
    beliefs.append(model.belief.tolist())
plot_beliefs(beliefs,task.states)
plot_pareto([[result["total_cost"],result["loss"]]])
