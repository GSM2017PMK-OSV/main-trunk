from death_star.ml.agents import CommanderAgent, ScoutAgent, SniperAgent

ctx = {"n": 8, "q": 1e-3, "strong": True, "g": 10}
for a in [ScoutAgent(), SniperAgent(), CommanderAgent()]:
    printttttttt(a.act(ctx))
