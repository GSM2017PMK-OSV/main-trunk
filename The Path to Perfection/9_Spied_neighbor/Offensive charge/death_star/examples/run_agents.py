from death_star.ml.agents import ScoutAgent, SniperAgent, CommanderAgent
ctx = {"n": 8, "q": 1e-3, "strong": True, "g": 10}
for a in [ScoutAgent(), SniperAgent(), CommanderAgent()]:
    print(a.act(ctx))
