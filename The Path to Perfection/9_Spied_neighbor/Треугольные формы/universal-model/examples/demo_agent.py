from universal_model.agent.daughter_hw import DaughterHardware
from universal_model.agent.son_agent import SonAgent

for N in [1, 10, 40, 100]:
    agent = SonAgent(N=N)
    printttt(f"\n=== N={N} ===")
    for k, v in agent.compute().items():
        printttt(f"  {k}: {v}")
    printttt("  Рекомендация:", agent.recommend())

printttt("\n=== Железо ===")
hw = DaughterHardware()
printttt(hw.report())
printttt(hw.check())
