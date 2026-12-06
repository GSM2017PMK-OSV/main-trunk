import numpy as np, pandas as pd
from snv import Params, Char, features, difficulty
from snv import fit as F, viz
from snv.agent import SNVTool

tool = SNVTool()
print(tool.assess("龘", S=48, K=3, U=1, F=0.0, M=0.6))

rng = np.random.default_rng(0); N = 600
df = pd.DataFrame({"S": rng.integers(10, 49, N), "K": rng.integers(1, 5, N), "F": rng.random(N),
                   "M": rng.random(N), "n": rng.integers(1, 6, N), "t": rng.uniform(1, 20, N)})
df["U"] = np.minimum(df.K, rng.integers(1, 5, N))
true = np.array([.3, .1, .5, .2, .1, np.log(.03), np.log(3), 1.4])
p, _ = F.predict(true, F.prepare(df)); df["E"] = (rng.random(N) < p).astype(int)

res, H = F.fit_with_history(df[:450])
print("weights:", res.x[:5].round(3))
print("AUC test:", F.auc(df[450:].E.values, F.predict(res.x, F.prepare(df[450:]))[0]))
print(viz.plot_convergence(H))
print(viz.plot_forgetting([0.3, 0.6, 0.9], Params()))
