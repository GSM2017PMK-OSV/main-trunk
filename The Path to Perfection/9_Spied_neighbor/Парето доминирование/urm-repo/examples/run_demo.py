import json

from urm import URM, Source, Task, optimize, plot_beliefs, plot_pareto

task = Task(
    states=["safe", "unsafe"],
    actions=["launch", "delay"],
    prior=[0.6, 0.4],
    loss=[[0, 100], [10, 0]],
    needs=["facts", "verification"],
    deadline=10,
    budget=100,
    effort_limit=10,
    quality_min=0.85,
    risk_limit=0.15,
)

sources = [
    Source("database", 2, 1, 1, 0.95, 1, 0.02, 1, 0.9),
    Source("expert", 10, 2, 2, 0.98, 0.8, 0.01, 1, 0.95),
]

model = URM(task, sources)
likelihoods = {
    "database": [0.8, 0.2],
    "expert": [0.95, 0.05],
}
coverage = {
    "database": ["facts"],
    "expert": ["verification"],
}
result = optimize(model, likelihoods, coverage)
printt(json.dumps(result, indent=2, ensure_ascii=False))

beliefs = [task.prior.tolist()]
for sid in result["sources"]:
    model.update(sid, likelihoods[sid])
    beliefs.append(model.belief.tolist())
plot_beliefs(beliefs, task.states)
plot_pareto([[result["total_cost"], result["loss"]]])
