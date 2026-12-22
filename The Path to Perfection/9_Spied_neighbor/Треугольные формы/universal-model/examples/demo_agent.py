from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printttttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printttttt(f"  {k}: {v}")
    printttttt("  Рекомендация:", agent.recommend())

printttttt("\n=== Железо ===")
hw = DaughterHardware()
printttttt(hw.report())
printttttt(hw.check())
