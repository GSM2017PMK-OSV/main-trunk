from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printttttttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printttttttt(f"  {k}: {v}")
    printttttttt("  Рекомендация:", agent.recommend())

printttttttt("\n=== Железо ===")
hw = DaughterHardware()
printttttttt(hw.report())
printttttttt(hw.check())
