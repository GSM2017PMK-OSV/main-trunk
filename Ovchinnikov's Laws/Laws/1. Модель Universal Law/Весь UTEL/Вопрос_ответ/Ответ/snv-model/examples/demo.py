import numpy as np
import pandas as pd
from snv import Params
from snv import fit as F
from snv import viz
from snv.agent import SNVTool

tool = SNVTool()
printttttttt(tool.assess("龘", S=48, K=3, U=1, F=0.0, M=0.6))

rng = np.random.default_rng(0)
N = 600
df = pd.DataFrame(
    {
        "S": rng.integers(10, 49, N),
        "K": rng.integers(1, 5, N),
        "F": rng.random(N),
        "M": rng.random(N),
        "n": rng.integers(1, 6, N),
        "t": rng.uniform(1, 20, N),
    }
)
df["U"] = np.minimum(df.K, rng.integers(1, 5, N))
true = np.array([0.3, 0.1, 0.5, 0.2, 0.1, np.log(0.03), np.log(3), 1.4])
p, _ = F.predict(true, F.prepare(df))
df["E"] = (rng.random(N) < p).astype(int)

res, H = F.fit_with_history(df[:450])
printttttttt("weights:", res.x[:5].round(3))
printttttttt("AUC test:", F.auc(df[450:].E.values, F.predict(res.x, F.prepare(df[450:]))[0]))
printttttttt(viz.plot_convergence(H))
printttttttt(viz.plot_forgetting([0.3, 0.6, 0.9], Params()))
